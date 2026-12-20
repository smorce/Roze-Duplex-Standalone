# Magnitude 経路（fork + 音声 sidecar）

`[duplex] llm = "magnitude"` にすると、返答の生成を
[magnitudedev/magnitude](https://github.com/magnitudedev/magnitude)（Apache-2.0）の
推論エンジンへ切り替えます。ATD（発話の区切り・割り込み）と speech.cpp（TTS / ASR）は
現行経路と同じものを使います。既定は `"magnitude"` で、`"transformers"` に戻すこともできます。

現行経路との違い:

| | 現行（transformers） | Magnitude 経路 |
|---|---|---|
| 返答の生成 | Gemma 4 E4B bnb-4bit + MTP を in-process | fork した magnitude-engine（GGUF QAT、CUDA） |
| 音声の入れ方 | 自分の KV キャッシュへ 480ms ごとに追記 | 音声を 5.76s 窓でエンコードし、**同じリクエストの KV 末尾へ行として追記**（`live_kv = true`）。false なら行をプロンプトへ注入して投げ直す |
| 巻き戻し | KV を crop | 同じリクエストの KV を `crop`（生成済み行だけ捨てる）。false なら下書きを捨てて投げ直す |
| 訂正音声 | モデルターン内へ追記 | 同じ user ターンへ 2 つ目の音声ブロックとして置く |

## 1. fork を当てる

差分の正本はこのリポジトリの `docs/magnitude-fork.patch`（1,812 行）。上流は `3df816f`
（CLI 0.3.42 と同日）です。S15 の 821 行に、生成中の KV 追記・crop の API（S16）を足したものです。

```sh
git clone https://github.com/magnitudedev/magnitude.git
cd magnitude
git checkout 3df816f
git apply /path/to/Roze-Duplex-Standalone/docs/magnitude-fork.patch
```

差分が触るのは 14 ファイル＋`Cargo.lock` と `inference/engine/cli/Cargo.toml` です。

| ファイル | 変更 |
|---|---|
| `inference/engine/families/contracts/src/{inputs,lib}.rs` | `HostFeatureRows`（外から渡す F32 行）と `PreparedModelInput::with_host_features` |
| `inference/engine/src/host.rs` | `HostArtifacts::prepare_conditioned_input(tokens, [(range, rows)])` |
| `inference/engine/executor/src/domain/{ownership,input}.rs` | host 行を `FeatureRef` として公開、span の identity が host 行でもよい、`append_input` / `crop_state` |
| `inference/engine/src/worker/{execution,session,client,protocol}.rs` | シャードのオーバーレイ源、`HostMessage::{Append,Crop}` の受け渡し |
| `inference/engine/generation/src/{lib,controls}.rs` | `append_prompt` / `crop_generated`、出力 token の `epoch`、停止抑制の rebase |
| `inference/engine/scheduler/src/{owner,protocol}.rs` | 追記・crop をラウンド境界で適用（`WorkerCommand::{Append,Crop}`） |
| `inference/engine/cli/src/main.rs` | `POST /v1/spike/audio` と `/v1/spike/duplex/{start,poll,command}` |

`/v1/spike/audio` はスパイク専用の口です（`input_audio` content part とエンジン内蔵
エンコーダは未実装）。MVP は sidecar 方式なのでこの口で足ります。

## 1.5 生成中の追記・crop（S16）

`/v1/spike/duplex/*` は 1 リクエストを開いたまま、音声行の追記と巻き戻しを受ける口です。

| メソッド | 本文 | 意味 |
|---|---|---|
| `POST /v1/spike/duplex/start` | `prompt` / `audio` / `max_tokens` / `ignore_eos` … | リクエストを開き `id` を返す |
| `POST /v1/spike/duplex/poll` | `id` / `since` / `wait_ms` | 新しい出力（`tokens` / `epochs`）と完了を返す |
| `POST /v1/spike/duplex/command` | `id` + `audio`/`before`/`after`、`crop`、`cancel`、`close` | KV 末尾へ追記、または生成行を捨てる |

- 追記は**ラウンド境界**で適用されます。エンジンは受理だけを先に返し、生成は止めません。
- 出力の各 token は `epoch` を持ちます。追記・crop のたびに増えるので、クライアントは
  「旧 epoch の遅れて届いた token」を捨てられます（crop 直後の旧世代 token 対策）。
- `crop` は生成済みの行だけを捨て、プロンプト（音声 span を含む）は残します。
- 追記は **Plain・greedy・位置を持たない選択制御**（停止 token の抑制だけ）に限ります。
  文法制約や reasoning budget 付きのリクエストは追記を受け付けず、クライアントは投げ直しへ落ちます。

## 1.6 音声 sidecar のチャンクキャッシュ（S18）

音声塔は 12 フレーム（480ms）チャンクの局所注意なので、直前 1 チャンクの各層の出力があれば
新しい 1 チャンクだけ計算できます。`magnitude_audio.py` は tick ごとに 5.76s 窓を作り直さず、
各層の出力（1 チャンク）を保持して 4 チャンク（48 フレーム）を入力し、最後の 1 チャンクの行だけ
返します。新しいチャンクの末尾 1 フレームは次の音声が来るまで短縮されるため、直前チャンクごと
作り直します。

- 定常 tick の sidecar は **15〜21ms**（5.76s 窓の作り直しは 55〜68ms、S16）。48 フレームの
  層は `torch.compile` で 1 グラフに焼きます。ターン先頭で窓が育つ 12/24/36 フレームは eager
  （20〜40ms）です。
- 窓が前回の続きでない（ターン・訂正の先頭）ときは、その窓だけで計算し直します。起動時は
  0.48s〜5.76s の全長を warmup します（飛ばすとその長さの初回に 0.5〜1.0 秒かかり、
  mic のフレームが落ちます）。
- 240ms tick（6 行）はチャンク境界（12 行）に合わないため、現状は 5.76s 窓の経路に落ちます。
- 戻し方: `magnitude_audio.py --full-window` または `MAGNITUDE_AUDIO_FULL_WINDOW=1` で、
  S16 までと同じ「毎 tick 5.76s 窓」の経路になります。

## 2. ビルドする

```sh
cd inference
cargo build --release -p magnitude-engine-cli --bin magnitude-engine
```

- フルビルド 11 分 44 秒 / 差分ビルド 2〜2.5 分（349 crate、バイナリ 1.3GB、28 コア）。
- **`target/runtime/` に `libnvrtc` を置く**。素の `cargo build` では空のままで、
  無いと CUDA デバイスが admission で棄却され、**黙って CPU に落ちる**（ロード 204 秒）。
  公式配布物（`~/.magnitude/releases/artifacts/<ver>/*/runtime/`）から
  `libnvrtc.so.12` と `libnvrtc-builtins.so.12.9` をコピーする。

## 3. エンジンを起動する

`config.toml` の `engine_binary` / `inference_model` / `inference_projector` を環境に合わせれば、
次のスクリプトで起動できます。

```sh
./start-magnitude.sh
```

直接実行する場合:

```sh
M=~/.magnitude/models/hub/models--unsloth--gemma-4-E4B-it-qat-GGUF/snapshots/<sha>
magnitude-engine \
  --model "$M/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf" \
  --projector "$M/mmproj-F16.gguf" \
  --host 127.0.0.1 --port 10101 --device cuda \
  --cache-dir ~/.magnitude/cache/kernels --context-tokens 8192
```

VRAM は 6.0〜6.1 GiB。ロード 25〜95 秒。ATD 3.6 GiB・TTS と同居しても 16 GiB 前後です。

## 4. duplex_engine.py を Magnitude 経路で起動する

```sh
# config.toml の [duplex] llm を "magnitude" にする（[magnitude] のパスも確認）
cd Roze-Duplex-Standalone
DUPLEX_PYTHON=~/env2/work/aituber-fullduplex/.venv/bin/python \
  ~/env2/work/aituber-fullduplex/.venv/bin/python duplex_engine.py --config config.toml
```

engine は起動時に **音声塔の sidecar（`magnitude_audio.py`）を子プロセスで常駐**させます。
sidecar は `[magnitude] sidecar_python` の Python（torch + transformers）で動き、
5.76s 窓 → 音声塔 → `embed_audio` 射影 → 末尾 12 行（480ms ぶん）を返します。
起動時に 1 回 warmup を払います（最初の tick が 3.3 秒かかるため。実測）。

現行 engine と同時起動はできません（現行は空き VRAM 20GiB を要求）。
Magnitude の `/health` は engine 起動前に確認します。未起動時は明示エラーで終了し、
Transformers へ自動フォールバックしません。

## 4.5 全プロセスを 1 コマンドで起動する

```sh
DUPLEX_PYTHON=~/env2/work/aituber-fullduplex/.venv/bin/python \
ROZE_PYTHON=~/env2/work/aituber-fullduplex/.venv-server/bin/python ./start.sh
```

Magnitude serve → duplex engine（音声 sidecar を子プロセス起動）→ Web server の順に ready を待ちます。
Ctrl+C で、このスクリプトが起動したプロセスをまとめて停止します。起動済みの Magnitude は再利用し、
その場合は終了対象に含めません。

server の venv がリポジトリ外にある場合は `ROZE_PYTHON` も指定します。未指定なら
`start-server.sh` はリポジトリ内の `.venv-server` を使います。

## 5. 確認する

```sh
# 4 シナリオのファイル入力ゲート（通常応答・割り込み訂正・相づち・沈黙）
python -m tools.magnitude_gate --scenario all --base http://127.0.0.1:17963 \
  --dir ~/env2/work/aituber-fullduplex/waves/s1 --tail 12 --overlay-delay 1.8

# 240ms tick の予算（sidecar → 投げ直しの p50/p95）
python spikes/s15_tick_budget.py --wav waves/s1/s01_a.wav --tick-ms 240

# 同じ予算を追記経路で測る（resubmit と live を同じ実行で比較）
python spikes/s16_tick_budget.py --wav waves/s1/s01_a.wav --tick-ms 240

# 生成途中の訂正（crop あり / なし）と、追記の反映待ち
python spikes/s16_duplex_probe.py --repeat 3 --wait-tokens 6 --decode

# 10 シナリオの訂正反映
python spikes/s15_magnitude_session.py --limit 10 --out spikes/out/s15_session.json
```

## 既知の制約（MVP）

- **数値一致**（S18）。媒体行の per-layer 入力（PLE）は、HF の実装（`<pad>` の token
  identity ＋ scatter 後の音声行の射影）とエンジンの作り方が **bit 一致**（max_abs 0、
  cos 1.0）。S14 の「別物」は参照側が scatter 前の埋め込みで射影していた測定ミスでした。
  残差は重み形式（QAT q4 と bf16）で、token では 4 中 3 一致（HF `りんごを個` /
  engine `りんご3個`）。同じ重み形式（F16 GGUF）での再測が次の一手です。
- 生成中の KV 追記・crop は `live_kv = true`（既定）で使う。`false` にすると S15 の
  投げ直し経路へ戻る。追記はラウンド境界なので、音声がモデルに届くまで最大 1 ラウンド待つ。
- 文節の先読み再利用（`keep_speculative`）はしない（捨てるだけ）。
- 返答の文節を再生キューへ渡したあとは、`playing=True` の前でも再生待ちとして割り込みを受け付ける。
  再生終了まで `generation_done` を保持するのは両経路共通の状態管理。
- sidecar は S18 のチャンクキャッシュで **15〜21ms**。残る tick の外れ値は追記の
  ラウンド境界待ち（p50 は 480ms tick で 72.5ms、p95 84.1ms）。追記そのものは 6〜24 行で
  p50 9ms 前後（行数にほぼ依存しない）。
- 追記直後に届く旧 epoch の token はクライアントが捨てる。捨てないと下書きと訂正後の
  答えが連結される（`crop` なしの実測）。
