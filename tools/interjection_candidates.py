"""感嘆語の候補 WAV を書き出す。耳で選び、採用する id を interjections.toml の use に残す。

usage（リポジトリの直下で）:
  python tools/interjection_candidates.py                 # 全部の語。.runtime/interjections へ
  python tools/interjection_candidates.py --only ふふっ えっ
書き出し先の index.html をブラウザで開くと、並べて試聴できる。engine の起動は不要。
"""
import argparse
import html
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from duplex_engine import ClauseSynthesizer, _wav_seconds  # noqa: E402
from interjections import InterjectionBank  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>感嘆語の候補</title>
<style>body{font-family:sans-serif;margin:2em}td,th{padding:.4em .8em;text-align:left}
audio{width:220px;display:block}</style>
<h1>感嘆語の候補</h1>
<p>n = 普段の話し方、t = タグ付き。採用する id を interjections.toml の use に残し、engine を再起動します。</p>
<table>%s</table>
"""


def build_synth(config):
    def resolve(value):
        path = Path(os.path.expanduser(value))
        return str(path if path.is_absolute() else ROOT / path)

    reference = resolve(config['speech_reference']) if config.get('speech_reference') else None
    if reference and not Path(reference).is_file():
        print('参照音声がありません（参照なしで生成します）:', reference, file=sys.stderr)
        reference = None
    synth = ClauseSynthesizer(
        resolve(config.get('tts_binary') or config['speech_binary']), config['speech_model'],
        backend=config.get('tts_backend', 'speech'), device=config.get('speech_device', 'gpu'),
        steps=int(config.get('speech_steps', 24)), seed=int(config.get('speech_seed', 42)),
        threads=int(config.get('speech_threads', 14)), reference=reference,
        codec_decoder=config.get('speech_codec_decoder'),
        instructions=config.get('speech_instructions'),
        tag_prefix=config.get('speech_tag_prefix'), wrap_tag=config.get('speech_wrap_tag'))
    synth.ack_phrases = []      # 相づちはここでは要らない
    return synth


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(ROOT / 'config.toml'))
    ap.add_argument('--bank', default=str(ROOT / 'interjections.toml'))
    ap.add_argument('--out', default=str(ROOT / '.runtime' / 'interjections'))
    ap.add_argument('--only', nargs='*', help='表の name で絞る')
    args = ap.parse_args()

    config = tomllib.loads(Path(args.config).read_text(encoding='utf-8'))['duplex']
    entries = [(index, entry) for index, entry in enumerate(InterjectionBank.load(args.bank).entries)
               if not args.only or entry.name in args.only]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    synth = build_synth(config)
    synth.start()
    rows, failed = [], 0
    try:
        for index, entry in entries:
            cells = []
            for candidate in entry.candidates():
                wav = synth.synthesize_candidate('bank_%d_%s' % (index, candidate), entry, candidate)
                if wav is None:
                    failed += 1
                    print('失敗', entry.name, candidate, synth.errors[-1:], file=sys.stderr)
                    continue
                name = '%02d_%s_%s.wav' % (index + 1, entry.name, candidate)
                (out / name).write_bytes(wav)
                print('%s  %.2fs' % (name, _wav_seconds(wav)))
                cells.append('<td>%s<audio controls preload="none" src="%s"></audio></td>'
                             % (candidate, html.escape(name)))
            rows.append('<tr><th>%s</th>%s</tr>' % (html.escape(entry.name), ''.join(cells)))
    finally:
        synth.close()
    (out / 'index.html').write_text(PAGE % '\n'.join(rows), encoding='utf-8')
    print('書き出し先:', out)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
