起動:
```
.\start.ps1
```
http://127.0.0.1:17963

これでMagnitude、engine＋音声sidecar、Webサーバーが順に立ち上がります。engine 用と server 用の
Python は、リポジトリ内の `.venv-engine` / `.venv-server`、なければ実測済みの
`$HOME/env2/work/aituber-fullduplex/.venv` / `.venv-server` を自動で使います。
別の環境を使う場合は `DUPLEX_PYTHON`（engine 用）と `ROZE_PYTHON`（server 用）を指定してください。
readyになったらブラウザで http://127.0.0.1:17963 を開いてください。

停止は、起動したターミナルで Ctrl+C を1回です。全プロセスが閉じます。

PowerShell から起動する場合は、リポジトリのフォルダで次を実行します（実体は WSL2 内の
`./start.sh` を呼ぶラッパーです。ディストリビューション名が違う場合は `-Distro` で指定）。

```powershell
.\start.ps1
```


# Roze Duplex Standalone

https://github.com/smorce/Roze-Duplex-Standalone

AITuber Full-duplex の音声会話系を、配信プラットフォームから切り離したスタンドアロンアプリです。
ローカルにダウンロード済みのモデルを使い、ブラウザのマイクとテキスト入力の両方からロゼと会話できます。

- ATD（`fishaudio/realtime1-mini-atd`、bnb 4bit）で発話終了・相づち・割り込みを判定
- 既定は fork した **Magnitude + Gemma 4 E4B QAT**。480ms ごとの音声行を、生成中の同じ KV へ追記
- 設定で従来の Transformers（Gemma 4 E4B-it bnb 4bit + MTP **k=2**）へ戻せる
- テキスト入力を同じ会話履歴へ入れ、音声と共通の Gemma・TTS・口パク経路で返答
- irodori-cpu の常駐 worker（Irodori-TTS v5 MF、Fast Decoder）で合成。返答まるごとを 1 回で合成し、100 文字を超えるときだけ分ける（`config.toml` の `reply_whole_chars`。0 にすると、最初の文節は即座に、2 つ目以降は `reply_batch_chars` 文字ずつの方式に戻る）
- Haas-ja-v1.5 のストリーミング ASR で、発話中の自分の吹き出しを逐次更新
- 聞きながらのドラフト、割り込み後の答え直し、相づち、古い会話の抽出要約への畳み込み
- 左 2/3 の静止画・口パク・USER／ロゼの波形と文字起こし、右 1/3 の吹き出し会話

**TV ページ、CRT 効果、身ぶり動画、配信プラットフォームの server／発話キューは含みません。**
配信プラットフォームのプロセスを起動・停止する必要もありません。

## 構成

```text
ブラウザ（マイク / テキスト / 会話 / 波形 / 口パク付き再生）
    │ HTTP + WebSocket :17963
    ▼
server.py + duplex_runtime.py（Windows または WSL）
    │ TCP 1行1JSON :17965
    ▼
duplex_engine.py（WSL）
    ├─ ATD 4bit
    ├─ 音声塔 sidecar（5.76s 窓 → 音声行）
    ├─ magnitude-engine :10101（fork、GGUF QAT、live KV 追記）
    ├─ irodori-cpu 常駐 TTS worker（CPU）
    ├─ speech.cpp 0.20.0 ASR（CPU、Haas-ja-v1.5 streaming）
    └─ speech.cpp 0.20.1 MaAI VAP v3（CPU、早期 END・猶予の短縮と記録。無くても動く）
```

配信プラットフォーム側の 17863／17865 とは別に、**Web=17963、engine=17965** を使います。
TTS と音声塔 sidecar は engine の子プロセスとして常駐します。Magnitude は独立プロセスです。
従来経路を選んだ場合は、Magnitude / sidecar の代わりに Gemma 4bit + MTP assistant を in-process で使います。

## 必要なもの

### ハードウェア / OS

- Windows + WSL2 Ubuntu 24.04（実測環境）
- NVIDIA RTX 4090 24GB 相当
- 既定の Magnitude 経路では、engine 起動前の空き VRAMは **10GiB 以上**（`min_free_vram_gib`）
- GPU ドライバの更新は不要です。従来の実測環境は driver 528.24 / CUDA 12.0 です。

Magnitude 本体は約 6.0GiB、音声塔 sidecar は約 1GiB です。従来の Transformers 経路では、
Gemma 4bit・MTP assistant・ATD 4bit・常駐 TTS の ready 時使用量は 13.4GiB で、空き 20GiB を要求します。
別のアプリが GPU を使用中なら、先にそちらの利用を調整してください。

### モデル / 外部プログラム

重み・speech.cpp・irodori-cpu はこの Git リポジトリに含めていません。`config.toml` で場所を指定します。

| 依存 | 既定値 / 備考 |
|---|---|
| ATD | `~/env2/work/aituber-fullduplex/models/realtime1-mini-atd` |
| Gemma 4 E4B-it | `~/env2/work/aituber-fullduplex/models/gemma-4-E4B-it` |
| Magnitude fork / QAT GGUF | `[magnitude] engine_binary` / `inference_model` / `inference_projector` |
| MTP assistant | `~/env2/work/aituber-fullduplex/models/gemma-4-E4B-it-assistant` |
| speech.cpp 0.20.0 | `~/GPU/EvenHub-app/speech.cpp-0.20.0/build/speech` |
| speech.cpp 0.20.1 / VAP | 任意。`vap_binary` / `vap_model`（[docs/vap-shadow.md](docs/vap-shadow.md)） |
| irodori-cpu 0.2.1 | `~/.local/bin/irodori-cpu` |
| TTS | `irodori-tts-v5-mf`、CPU 6 threads、steps=4、Fast Decoder |
| ASR | `haas-ja-v1.5`、CPU 6 threads、160ms chunk、intended |
| Python | 3.12 |
| ffmpeg | ファイル入力ゲートを使う場合 |

モデルを別場所へ置く場合は `atd_dir`、`gemma_dir`、`mtp_assistant_dir` を変更してください。
相対パスは `config.toml` のあるディレクトリから解決します。別の設定ファイルを使う場合は、
起動スクリプトへ `--config /path/to/config.toml` を渡せます。

**起動経路は Hugging Face offline モードです。** `start-engine.sh` を使わない直接実行でも、
Gemma / MTP / ATD の Transformers 読み込みはローカルファイルだけを使います。
ATD・Gemma・MTP のディレクトリや speech.cpp が見つからない場合は、自動取得せず終了します。
speech.cpp / irodori-cpu 側の TTS / ASR モデルも、起動前にローカルキャッシュへ用意してください。
Magnitude の fork 適用・ビルド・QAT GGUF の指定は [docs/magnitude.md](docs/magnitude.md) を参照してください。

既定の表示用 ASR は speech.cpp 0.20.0 の `haas-ja-v1.5`（CPU・160ms chunk・
`transcript_mode=intended`）です。発話中の partial と確定文は同じ「あなた」の吹き出しへ
表示され、フィラー・言い淀みを除いた確定文が会話履歴にも入ります。ATD と Gemma の
音声入力・ターン判定は従来どおりで、ASR が停止しても会話は継続します。
`asr_streaming=false` と parakeet の設定で、ターン終了後に一括認識する従来経路へ戻せます。

既定の TTS worker は irodori-cpu 0.2.1 の `irodori-tts-v5-mf`（6 threads・Fast Decoder）です。
従来の speech.cpp GPU / `irodori-tts:q8_0` とは別モデルなので、同じ seed でも声は同一では
ありません。`config.toml` の `tts_backend` 周辺のコメントどおりに設定すると従来経路へ戻せます。

### モデルと実行プログラムの入手先

初回の準備では、各配布元の条件を確認して取得します。通常起動では再ダウンロードしません。

- [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)
- [google/gemma-4-E4B-it-assistant](https://huggingface.co/google/gemma-4-E4B-it-assistant)
- [fishaudio/realtime1-mini-atd](https://huggingface.co/fishaudio/realtime1-mini-atd)
- [nyosegawa/speech.cpp](https://github.com/nyosegawa/speech.cpp) — ビルド方法、TTS / ASR モデルの取得方法
- [speech.cpp のモデル一覧とライセンス](https://github.com/nyosegawa/speech.cpp/blob/main/docs/models.md)
- [third-intelligence/Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) — Apache 2.0
- [nyosegawa/irodori-cpu](https://github.com/nyosegawa/irodori-cpu) — Apache 2.0、worker / Fast Decoder
- [Aratako/Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) — MIT、利用上の倫理条件も確認
- [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)

### ロゼの参照音声

参照音声はリポジトリに含めていません。従来と同じ声を使う場合は、利用権限のある参照音声を
`assets/reference.wav` へコピーし、`config.toml` の次の行を有効にしてください。

```toml
speech_reference = "assets/reference.wav"
```

`assets/reference.wav` は Git 管理対象外です。

## 環境構築

任意の場所へクローンし、以降はそのディレクトリで実行します。Windows PowerShell と WSL の
どちらの手順でも、パスを個人名入りで書き換える必要はありません。

### 1. engine（WSL）

既存の実測済み Python 環境を使う場合は、新規インストールなしで起動できます。

```bash
export DUPLEX_PYTHON="$HOME/env2/work/aituber-fullduplex/.venv/bin/python"
```

独立した環境を作る場合：

```bash
python3 -m venv .venv-engine
.venv-engine/bin/python -m pip install --upgrade pip
.venv-engine/bin/python -m pip install \
  --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1
.venv-engine/bin/python -m pip install -r requirements-engine.txt
unset DUPLEX_PYTHON
```

主な実測バージョンは torch 2.9.1+cu128、transformers 5.27.1 です。
ATD 配布側の requirements は別の Transformers 範囲を指定していますが、S4〜S9 は 5.27.1 で検証しています。
`trust_remote_code=True` は、ダウンロード済み ATD のローカルコードに対して使われます。

### 2. Web サーバー（Windows PowerShell）

```powershell
py -3.12 -m venv .venv-server
.\.venv-server\Scripts\python.exe -m pip install -r requirements-server.txt
```

サーバーだけ WSL で動かす場合は `.venv-server` を WSL に作り、同じ requirements をインストールしてください。

## 起動

### まとめて起動（WSL、既定の Magnitude 経路）

```bash
DUPLEX_PYTHON="$HOME/env2/work/aituber-fullduplex/.venv/bin/python" \
ROZE_PYTHON="$HOME/env2/work/aituber-fullduplex/.venv-server/bin/python" ./start.sh
```

これ 1 本で **Magnitude serve → duplex engine＋音声 sidecar → Web server** の順に起動し、
各プロセスの ready を待ちます。Magnitude がすでに起動していればそれを再利用します。
ブラウザで `http://127.0.0.1:17963` を開いてください。停止は **Ctrl+C** で、起動した全プロセスを閉じます。

server の venv がリポジトリ外にある場合は `ROZE_PYTHON` も指定します。未指定なら
`start-server.sh` はリポジトリ内の `.venv-server` を使います。

Magnitude 未起動時に `start-engine.sh` を単独実行した場合は、接続先と `start-magnitude.sh` を示す
エラーで終了します。**黙って Transformers へフォールバックしません。**

### 個別に起動する場合

```bash
# ターミナル 1: fork + QAT GGUF
./start-magnitude.sh

# ターミナル 2: ATD + 音声 sidecar + TTS / ASR
DUPLEX_PYTHON="$HOME/env2/work/aituber-fullduplex/.venv/bin/python" ./start-engine.sh

# ターミナル 3: Web
./start-server.sh
```

### Transformers 経路へ戻す場合

`config.toml` で `[duplex] llm = "transformers"` に変更し、engine と server を起動します。
Magnitude serve と音声 sidecar は使いません。

```bash
DUPLEX_PYTHON="$HOME/env2/work/aituber-fullduplex/.venv/bin/python" ./start-engine.sh
```

モデルロードと相づち音声の事前合成が終わり、`duplex engine listening on 127.0.0.1:17965` が出るまで待ちます。
空き VRAM が足りない場合は、モデルをロードせず終了します。

Windows PowerShell で server だけを起動する場合:

```powershell
.\start-server.ps1
```

WSL:

```bash
./start-server.sh
```

### ブラウザで開く

```text
http://127.0.0.1:17963
```

- **マイク**: ブラウザのマイク使用を許可して話しかけます。もう一度押すと停止します。
- **テキスト**: 右下へ入力し、送信ボタンまたは Enter で送ります。音声と同じ履歴・TTS・口パクを使います。
- **割り込み**: 返答の再生中に話しかける、または新しいテキストを送ると、再生を止めて答え直します。
- **クリア**: 会話・engine の状態・再生キューを消去します。
- 上部の `idle` / `listening` / `speaking` / `offline` と、ロゼのオンライン表示で状態を確認できます。

マイクはブラウザの AEC・ノイズ抑制・自動ゲインを有効にします。実機のスピーカー構成によっては、
ヘッドホンを使うか `mic_gate_while_playing = true` を検討してください。後者を有効にすると、
再生中の相づちと割り込みは効かなくなります。

## 停止

`start.sh` を使った場合は、そのターミナルで **Ctrl+C** を 1 回押します。
個別起動の場合は server、engine、Magnitude の各ターミナルで **Ctrl+C** を押します。

engine 終了時に常駐 TTS worker と音声 sidecar も閉じます。配信プラットフォームのサーバー／engine は、
この手順では起動も停止もしません。

## ファイル入力 / 疑似マイク

ffmpeg が読める音声ファイルを 16kHz mono Int16LE に変換し、壁時計どおりに送信できます。

ブラウザを開いて口パクを見る場合（ブラウザに再生権を残す）:

```powershell
.\.venv-server\Scripts\python.exe tools\file_gate.py `
  --input .\sample.wav --mic-only --tail 12 --out .runtime\file-gate.json
```

ブラウザなしで、WAV 取得と再生完了イベントまで自動確認する場合:

```powershell
.\.venv-server\Scripts\python.exe tools\file_gate.py `
  --input .\sample.wav --tail 12 --out .runtime\file-gate.json
```

`--speed 2` は入力と疑似再生を 2 倍速にします。実マイク相当の判定を確認するときは既定の 1 のままにしてください。

### Magnitude 経路のゲート（任意）

`[duplex] llm = "magnitude"` のときは、4 シナリオ（通常応答・割り込み訂正・相づち・沈黙）を
まとめて流せます。fork の当て方と起動順は [docs/magnitude.md](docs/magnitude.md) を見てください。

```bash
python -m tools.magnitude_gate --scenario all --dir ~/env2/work/aituber-fullduplex/waves/s1
```

### ターン間の間と割り込みの集計

engine のログから、返答までの間・次の発話までの間・割り込みの成否を集計します（読むだけで、GPU 不要）。
ログの残し方と表の見方は [docs/turn-gaps.md](docs/turn-gaps.md) を参照してください。

```bash
python3 tools/turn_gaps.py ~/roze-logs/*.log
```

## 画像・波形・口パク

元の画像は変更せず `web/assets/` へコピーしています。待機画像と全身口パク画像を同じ領域に
`object-fit: contain` で重ね、WAV の再生位置から 24コマ/秒で母音画像を選びます。
「う」「お」は素材どおり共通画像です。

左下の USER 波形はブラウザのマイクへ入力された実 PCM、ロゼの波形は再生中の WAV から作ります。
テキストだけのユーザー発話には音声がないため、USER 波形は平坦になります。
最新の文字起こしと会話時刻もここに表示します。

どちらの波形も右端が「今」で、1 本が約 21.3ms（表示幅は直近 3.84 秒）の同じ時間縮尺です。
ロゼ側は再生した音だけを足し、未再生の山は描きません。文節が替わっても波形は入れ替えず、
間や再生終了後は無音が右から流れて古い山が左へ抜けます。時間表示は上下とも表示窓の秒数です。

母音判定は LPC order 10・250〜4000Hz の20帯包絡を比較する処理を使い、無音・閉じ口・短い母音の平滑化も行います。

## テスト

### Python（GPU 不要）

```bash
.venv-server/bin/python -m pip install -r requirements-dev.txt
.venv-server/bin/python -m pytest -q
```

Windows では `.venv-server\Scripts\python.exe` を使います。engine のターンポリシー、テキストターン、
MTP フォールバック、要約、runtime の handshake、独立再生キュー、割り込み時の世代管理を対象にしています。

### JavaScript（GPU 不要）

```bash
npm install
npm test
```

Speech.cpp の母音フィクスチャによる判定、開閉、マイクのリサンプル・Int16 変換・波形通知、
session 未確定時の開始拒否を確認します。

### ブラウザ結合（GPU 不要、疑似 engine）

```bash
npx playwright install chromium
npm run test:browser
```

既存 Chrome を使う場合は `ROZE_CHROME` に実行ファイルを、別の Python を使う場合は `ROZE_TEST_PYTHON` に指定できます。
このテストは疑似 engine と独立サーバーを一時ポートで起動し、次を確認します。

1. 疑似マイク PCM → 会話表示 → WAV の実再生 → 母音「あ」画像 → 待機画像への復帰
2. テキスト送信 → 会話表示・最新文字起こし・波形 → 2 回目の WAV 再生完了

**ASR・Gemma・TTS の推論を代替するものではありません。** テストで起動したプロセスだけを終了します。

## ライセンス / 第三者コンポーネント

- **Gemma 4 E4B-it / MTP assistant**: 公式モデルカードの **Apache License 2.0** に従ってください。
  モデルカードに記載された利用条件と notices を確認してください。
- **Fish Audio realtime1-mini-atd**: **Fish Audio Community License 1.1**。モデルカードと
  [ライセンス](https://huggingface.co/fishaudio/realtime1-mini-atd/blob/main/LICENSE) に従ってください。
- **Irodori-TTS v4.1 Small**: **MIT License**。モデルカードの倫理上の制限（同意のない音声クローン、
  ディープフェイク・誤情報の禁止等）も確認してください。
- **speech.cpp**: **MIT License**。
- **MaAI VAP v3（京都大学版）**: **MIT License**。内蔵の Mimi エンコーダー（Kyutai）は **CC-BY-4.0**。
- **Parakeet Japanese ASR**: **CC-BY-4.0**。配布元のモデルカードに従ってください。
- 待機・口パク画像とロゼのキャラクター素材は、ユーザー提供素材をプロジェクト内へコピーしたものです。
  この README は素材自体への新しいオープンライセンスを付与するものではありません。
- `duplex_engine.py`、`duplex_runtime.py`、母音判定は AITuber Full-duplex の実装を元にしています。

自作コードはリポジトリの `LICENSE`（MIT-0）を参照してください。
公開時のコード利用条件と、キャラクター画像の公開・再配布権限は、リポジトリ管理者が別途確認する項目です。
モデル・speech.cpp・参照音声は再配布していません。

## 確認済みの範囲と残項目

- Python **90 件**、JavaScript **17 件**が成功。Chromium 結合 **1 件**は S11 で成功済み。
- Chromium 結合では、左 960px・右 480px、音声／テキストの会話 4 行、WAV 再生完了 2 件、
  再生失敗 0、母音「あ」の表示を実測。
- S17 の実機（WSL2 + RTX 4090）では、既定の Magnitude live_kv 経路で通常・訂正・相づち・沈黙の
  ファイル入力ゲート 4/4 と、訂正反映 9/10 を確認。
- **ユーザーの実マイク確認は未了**。実機では `tools/file_gate.py --mic-only` とテキスト送信の双方を確認してください。
- 実マイクの AEC、長時間会話、複数回の割り込みは実機確認が必要です。
- 同時に再生するのは最初に接続した 1 ページです。別ページを開いた場合は、先のページを閉じると再生権を引き継ぎます。
