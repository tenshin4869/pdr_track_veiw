# CLAUDE.md

## Project
修士研究。スマホの参加型センシングで集めた複数の PDR 歩行軌跡だけから、飲食店のテーブル・カウンター
単位の席数を推定する(論文の Phase 1: Construction)。総席数・家具位置・入口位置は事前に与えない。
現在の実装範囲は草稿 6 章の「軌跡を代表系列ごとに分類する」まで。席数推定の処理そのものは未定。

## Stack
Python 3.12 / uv / numpy・scipy・pandas・scikit-learn・matplotlib / pytest / ruff

## Structure
- `docs/` — 研究草稿(手法の仕様はここが唯一の正。読むのは該当する節だけでよい)
- `src/seatcount/` — 本体パッケージ。草稿の処理段階(PDR・アンカー・系列・分類)ごとにモジュールを分ける
- `src/seatcount/layout.py` — 実験環境の正解席配置。**評価・可視化専用。推定コードに渡さない**
- `scripts/` — 各ステップの実行スクリプト(`NN_xxx.py`、出力は `outputs/NN_xxx/`)
- `tests/` — pytest
- `data/20260917_実験データ/` — phyphox の zip(git 管理外。参加者の情報を含むため絶対にコミットしない)。
  読み込みは `seatcount.io` 経由で行う(フォルダ規則・被験者 009 の除外・006 の環境判定・ルート9=席8の別ルート
  はそこに実装済み)。`Location.csv`(GPS)は読まない
- **ルート8とルート9(どちらも席8)を同時に解析しない**。解析は必ず `seatcount.experiment.cache_for_mode` で
  `route8`(基本)/`route9`/`half` のどれかに限定する。可視化で並べて見せるのは可
- 歩き出し前にその場で30°超回転した録音は除外する(`pdr.has_valid_start`。`pdr_cache` が適用済み)
- 処理フロー全体: `docs/notes/pipeline.md`
- `outputs/` — 図・実験結果(git 管理外)
- `tasks/todo.md` — ロードマップと進捗 / `tasks/lessons.md` — 過去の指摘から得たルール

## Commands
uv は `~/.local/bin` にある(PATH に無ければ追加する)。
- テスト: `uv run pytest tests/test_xxx.py -q`(関連ファイルのみ)/ 全体: `uv run pytest -q`
- lint: `uv run ruff check .` / format: `uv run ruff format .`
- 依存追加: `uv add <pkg>`(追加前にユーザーに確認する)

## Conventions(間違えやすい点)
- 座標系: 歩行開始点(入口)が原点、+x が右・+y が上。角度は反時計回りが正で、Δθ>0 が左折(L)、Δθ<0 が右折(R)。角度差は必ず [-π, π) に wrap する
- 単位は m・s・rad で統一する
- 草稿で値が未確定のパラメータ(r, d, n_min, α, τ, δ, 各コストなど)は関数内に直書きしない。
  dataclass の設定にまとめ、仮の値であることをコメントに残す
- 乱数は seed を必ず引数で受け取る(実験の再現性のため)
- 関数の docstring には対応する草稿の節番号(例: "draft §6.4")を書く

## Working rules
- ロードマップ(`tasks/todo.md`)を1ステップずつ進め、検証結果をユーザーが確認してから次へ進む
- 手法が草稿と食い違う・草稿だけでは決まらない場合は、勝手に決めずに選択肢を示して相談する
- 草稿(`docs/`)はユーザーの文書。依頼がない限り編集しない
- 要求されていないリファクタリングや抽象化、依存の追加はしない

## Verification
- 変更したモジュールのテストを実行し、lint を通す。全テストは複数モジュールに影響する変更のときだけ
- アルゴリズムは合成データの正解(真の経路・曲がり角・テーブル)と照合して検証し、数値と図で示す
- 長い出力・図はコンテキストに流さず `outputs/` に保存し、要約だけを報告する
