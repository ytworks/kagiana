# kagiana

[![CI](https://github.com/ytworks/kagiana/actions/workflows/ci.yml/badge.svg)](https://github.com/ytworks/kagiana/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)

[English](README.md) | **日本語**

kagiana は SMILES のライブラリをファーマコフォアでスクリーニングします。モードは 2 つで、参照分子
1 つに対する 2D フィンガープリント類似度と、拘束付き埋め込みによる 3D マッチングです。CLI は人間
よりもプログラムが使うことを前提にしており、非対話・自己記述的で、終了コードが安定しています。

SMILES の列を持つ CSV を渡すとスコア列を追記します。それ以外の列は、受け取ったままの姿で返します。
スクリーニングは CPU のコアに分散し、1 分子が run 全体を止めることはなく、重い部分には CUDA 経路が
あります。

**どちらのモードを使うか。** ファーマコフォアとは、結合する分子が備えているはずの特徴についての
仮説です。仮説が「すでに効くと分かっている分子 1 つ」の形なら `pharm2d` を使います。トポロジカルな
特徴シグネチャを比較し、ライブラリを参照分子との類似度で並べます。合成データでの実行時間は
[実測のスケーリング](#実測のスケーリング)を参照してください。
仮説が「幾何」の形、つまり結晶構造やドッキングしたポーズから読み取った
座標付きの特徴型なら `pharm3d` を使います。各分子がそれらの特徴をクエリの望む位置に置く配座を実際に
取れるかを問い、埋め込めたポーズ数と最良の重ね合わせ精度を返します。

> **状態: バージョン 0.1、開発中。** CPU 経路と GPU 経路のどちらも実行しています。どのハードウェアで
> 何を測ったかは[検証状況](#検証状況)を参照してください。

- [特長](#特長)
- [仕組み](#仕組み)
- [必要なもの](#必要なもの)
- [インストール](#インストール)
- [クイックスタート](#クイックスタート)
- [入力ファイル](#入力ファイル)
- [出力ファイル](#出力ファイル)
- [CLI リファレンス](#cli-リファレンス)
- [並列化とタイムアウト](#並列化とタイムアウト)
- [再開](#再開)
- [GPU 高速化](#gpu-高速化)
- [トラブルシューティング](#トラブルシューティング)
- [開発](#開発)
- [ロードマップ](#ロードマップ)
- [コントリビュート](#コントリビュート)
- [検証状況](#検証状況)
- [ライセンス](#ライセンス)

## 特長

- **2 つのスクリーニングモード。** 2D ファーマコフォアフィンガープリントと、拘束付き埋め込みに
  よる 3D マッチング。
- **分子ごとの期限。** 埋め込みが収束しない分子は打ち切り、run は続行します。
- **マルチコア。** 分子をワーカープロセスに分散し、結果は入力順で、並列数を変えても同一です。
- **再開可能。** 中断した run は、どのファイルが残っているかではなく、自身が完了として記録した
  ところから再開します。
- **プログラム向け。** データは CSV、進捗は stderr、全行に status、失敗には理由、機械可読な実行
  サマリ、意味のある終了コード。
- **あなたの列はあなたのもの。** スコアしない列は書かれたまま引き継ぎます。

## 仕組み

**2D。** 参照分子とライブラリの各分子を 2D ファーマコフォアシグネチャにします。3 つの類似度は
1 つの共通ビット数から導くので常に整合します。3 つのカットオフをすべて満たした行が残ります。

**3D。** 各分子について、まず必要なフィーチャ型をそもそも持つかを調べ、距離境界行列を導き、距離が
クエリに収まるフィーチャと原子の割り当てを列挙し、それぞれで配座の埋め込みを試みます。スコアは
既定では埋め込めたポーズ数です。点間距離だけでは、同一平面上にない 4 点以上の特徴点の配置と
その鏡像を区別できません。`--max-pose-rmsd` が未指定で、各特徴点から最小二乗平面までの距離の
二乗平均平方根が 0.05 Å を超えると、実行ごとに一度だけ警告します。この許容値は警告にだけ使います。
`--quiet` で標準エラー出力への警告を抑えても、JSON サマリーには記録されます。

`--max-pose-rmsd F` を指定すると、割り当てた特徴点をクエリに重ね合わせた RMSD が
`F` Å 以下のポーズだけを数えます。特徴点の位置には fdef の重みを反映し、平行移動と回転だけで
重ね合わせます。鏡映は許しませんが、しきい値が緩いと鏡像も通り得ます。棄却したポーズも生成上限に
含まれます。採用数は探索した割り当てや配座の数に左右されます。

3D の拘束付き埋め込みは分子ごとに期限を設けます。RDKit の C++ 層で動き、
Python レベルの割り込みが届かないため、期限が過ぎたら親がワーカーを強制終了し、代替を起動します。

## 必要なもの

- Python 3.11 以降
- RDKit, pandas, numpy, tqdm（パッケージと一緒に入ります）
- CUDA 経路の場合: Linux x86_64、compute capability 7.0 以降の NVIDIA GPU、ドライバ 560.28 以降、
  CUDA ビルドの PyTorch

## インストール

チェックアウトから入れます。

```bash
git clone https://github.com/ytworks/kagiana.git
cd kagiana
uv venv --python 3.11
uv pip install -e .
```

テストを動かす場合は dev extra を入れます。

```bash
uv pip install -e ".[dev]"
```

CUDA 経路は、GPU のあるマシンで次のとおりです。

```bash
uv pip install --torch-backend=cu128 -e ".[gpu]"
```

そのマシンで何ができるかを確認します。

```bash
kagiana backends --json
```

### Docker

```bash
docker build -f docker/Dockerfile.cpu -t kagiana:cpu .
docker run --rm \
    -v "$PWD/examples:/work/data:ro" -v "$PWD/results:/work/results" \
    kagiana:cpu pharm3d \
        --library /work/data/library.csv \
        --pharmacophore /work/data/pharmacophore.csv \
        --out /work/results/pharm3d.csv
```

GPU イメージは x86_64 のホストと NVIDIA Container Toolkit が必要です。

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.gpu -t kagiana:gpu .
docker run --rm --gpus all kagiana:gpu backends
```

Compose なら `./data` と `./results` をマウントします。

```bash
docker compose -f docker/docker-compose.yml --profile cpu run --rm cpu backends
docker compose -f docker/docker-compose.yml --profile gpu run --rm gpu backends
```

## クイックスタート

以下はチェックアウト直後にそのまま動きます。入力は [`examples/`](examples/README.md) のものです。
出力先のディレクトリは必要に応じて作られます。

```bash
# まず入力を検査する。スクリーニングは行わない
kagiana validate --library examples/library.csv \
    --pharmacophore examples/pharmacophore.csv --json

# 2D: 参照分子 1 つに対してライブラリをスコアリングする
kagiana pharm2d \
    --library examples/library.csv \
    --query examples/reference.csv \
    --params examples/params.json \
    --out results/pharm2d.csv

# 3D: クエリを満たすポーズを各分子が何通り取れるかを数える
kagiana pharm3d \
    --library examples/library.csv \
    --pharmacophore examples/pharmacophore.csv \
    --out results/pharm3d.csv
```

### サンプル入力

| ファイル | 使う場所 | 内容 |
| --- | --- | --- |
| `examples/library.csv` | `--library` | 10 分子。列は `ID`, `SMILES`, `vendor_note` |
| `examples/reference.csv` | `pharm2d --query` | 参照分子 |
| `examples/pharmacophore.csv` | `pharm3d --pharmacophore` | 特徴点 3 つ |
| `examples/params.json` | `pharm2d --params` | シグネチャのパラメータと 3 つのカットオフ |

`library.csv` には SMILES として妥当でない行をわざと 1 つ入れてあります。失敗する行がどう見えるかが
最初の実行で分かるようにするためで、その行は理由付きで報告され、run 自体は終了コード 0 で終わります。
fdef は入っていません。必要ないからです。[特徴定義ファイル](#特徴定義ファイル)を参照してください。

上の例で `--jobs` を指定していないのは、このライブラリが小さすぎるからです。上げて効く場合と効かない
場合は[並列化とタイムアウト](#並列化とタイムアウト)にあります。

## 入力ファイル

### ライブラリ CSV

`SMILES` 列が必須です。それ以外の列は手を加えず出力へ引き継ぎます。セルは文字列として読むので、
ID の `00123` が `123` になることはなく、注記の `NA` が空欄になることもありません。

スコア列や診断列と同じ名前の入力列は事前に改名してください。スクリーニングと `validate` は
列名の衝突を入力エラーとして報告します。`validate` は `--params` または `--query` で 2D の列、
`--pharmacophore` で 3D の列を検査します。両モードを指定した場合と無指定の場合は両方を検査します。

```csv
ID,SMILES,vendor_note
LIB-001,NCCc1ccc(O)cc1,dopamine-like
LIB-002,NCCc1ccccc1,phenethylamine
```

### 参照分子 CSV

`pharm2d --query` 用です。`SMILES` 列を持ち、**先頭行**を参照分子として使います。2 行目以降は
無視するので、列や分子が余分にあるファイルもそのまま受け付けます。

```csv
SMILES,name
NCCc1ccc(O)cc1,reference ligand
```

### 特徴点 CSV

`pharm3d --pharmacophore` 用です。1 行 1 特徴点で、列は `feature_type`, `X`, `Y`, `Z`。
**2 点以上が必須です。** 座標はすべて有限の数でなければならず、`feature_type` は fdef が定義する
family でなければなりません。誤記はヒット 0 件の run ではなく入力エラーになります。

```csv
feature_type,X,Y,Z
Donor,-3.606,0.408,0.856
Acceptor,4.101,0.237,-0.398
Aromatic,1.412,-0.215,-0.031
```

点間の距離境界はこの座標から導きます。参照距離 `d` の各ペアについて、下限は
`max(0, d - limit_lower)`、上限は `d + limit_upper` です。**すべての**特徴点を満たす必要が
あります。

### 特徴定義ファイル

どの化学的特徴が存在するかを決めるのは fdef ファイルです。`--fdef` を指定しない場合は、RDKit が
自身と一緒にインストールする `BaseFeatures.fdef` を使います。8 つの family にわたる 27 フィーチャ
（`Donor`, `Acceptor`, `Aromatic`, `Hydrophobe`, `LumpedHydrophobe`, `NegIonizable`,
`PosIonizable`, `ZnBinder`）です。kagiana が独自の定義を持たないのは意図的で、RDKit のものは run が
import する RDKit に付いてくるため、結果の由来が追えるからです。

実際に使われているパスは次で表示できます。

```bash
kagiana validate --library your-library.csv --json
```

`--fdef` を渡せば自分のファイルで上書きできます。語彙を狭めたり広げたりするのはこの方法です。
fdef が定義する family が、特徴点 CSV の `feature_type` と params JSON の `skip_feature` で使える
語彙になります。`validate` はワーカーを起動する前に、実際に使う fdef とすべての feature type を
照合するので、誤記はライブラリ 1 本を走らせた後ではなく 1 秒以内に分かります。

知っておくとよい帰結が 2 つあります。既定はインストール済みの RDKit に由来するので、**RDKit を
更新すると分子の判定が変わりうる**ことです。`--resume` はこれを検知します。fdef の実体が run の
記録するキーに入っているので、2 つの定義集合の結果を混ぜるのではなく再スクリーニングします。
もう 1 つは、fdef が豊かなほど `pharm2d` が広い距離ビンを必要とすることです。
[トラブルシューティング](#トラブルシューティング)を参照してください。

### params JSON

`pharm2d --params` 用です。7 つのキーすべてが必須で、隠れた既定値はありません。

```json
{
  "n_maxpoint": 3,
  "bins": [[0, 2], [2, 3], [3, 6], [6, 7], [7, 8], [8, 9], [9, 10], [10, 11], [11, 12]],
  "skip_feature": ["ZnBinder"],
  "chunksize": 100000,
  "tanimoto_cutoff": 0.6,
  "simpson_cutoff": 0.6,
  "dice_cutoff": 0.6
}
```

`n_maxpoint` はシグネチャの最大特徴点数で、2 または 3 を指定します。`bins` は
トポロジカル距離のビンで、`0 ≤ lower < upper` を満たす有限な 2 要素組の非空リストとして与えます。
`skip_feature` は除外する family で、リスト・単一の文字列・null のいずれでも構いません。`chunksize` は
一度に読むライブラリの行数で、1 以上です。各カットオフは 0 以上 1 以下の有限値です。
行が残るのは**3 つすべて**のカットオフを満たしたときだけです。

3 つのカットオフと `chunksize` はコマンドラインで上書きできますが、`n_maxpoint`、`bins`、
`skip_feature` はできません。run のフィンガープリントは常に params ファイルと一致します。

## 出力ファイル

### 列

入力の列のうしろにスコア列、その後ろに診断列が付きます。

| モード | スコア列 | 診断列 |
| --- | --- | --- |
| `pharm2d` | `tanimoto`, `dice`, `simpson` | `status`, `elapsed_s` |
| `pharm3d` | `match`, `numMatch` | `status`, `elapsed_s`, `stage`, `best_rmsd`, `best_pose_rmsd` |

`match` は必要なフィーチャ型をそもそも持つか、`numMatch` は条件を満たすポーズを何個埋め込めたか
です。`stage` はどの経路がその行を作ったか（`cpu`、`gpu_prefilter_pass`、
`gpu_prefilter_reject`）、`best_rmsd` は GPU プリフィルターの最良の剛体フィットで、CPU 経路では
誰も測っていないので空欄になります。

両バックエンドで `best_pose_rmsd`（Å）を常に出力します。`--max-pose-rmsd` で棄却したものを含め、
評価した拘束付きポーズ全体の RMSD の最小値です。未測定なら空欄です。ヒットを `best_pose_rmsd` の
昇順に並べると、クエリに最もよく重なるものから確認できます。

両モードとも入力順を保ち、無名の行番号列を付けません。ヒットを元の行と照合する場合は入力に ID 列を含めてください。

### 行の status

| 値 | 意味 |
| --- | --- |
| `ok` | 正常にスコアリングした |
| `no_feature` | スクリーニングは正常。必要なフィーチャを持たない |
| `parse_error` | セルが分子を表していない（解釈不能、または空） |
| `timeout` | `--timeout` を超えてワーカーが強制終了された |
| `error` | スコアリングが例外を投げた。理由は診断ログにある |

`no_feature` と `timeout` は `pharm3d` だけのものです。2D にはフィーチャの有無を判定する段が無く、
また 2D のワーカーは期限なしで動きます。フィンガープリントの構築は距離幾何の埋め込みのようには
止まらないからです。

正常にスコアリングできなかった行は `<out>_errors.jsonl` にも書かれます。結果 CSV はスキーマを保ち、
説明はその隣に置きます。

### ファイル名

どちらのモードでも `--out R.csv` で次のファイルを出力します。2D は常に分割して読み込みます。
3D は既定で一括、`--large` 指定時は `--chunksize` 行ずつ読み込みます。

| ファイル | 内容 |
| --- | --- |
| `R.csv` | 全行とスコアおよび判定結果。`--no-all-rows` で省略 |
| `R_screened.csv` | 2D で全カットオフを満たした行、または 3D で `numMatch > 0` の行 |
| `R_errors.jsonl` | エラーがある場合のみ、その理由を記録 |

**v0.1 開発中の移行方法**　2D のヒットは `R_screened.csv`、全行は `R.csv`（旧 `R_all.csv`）から
読み取ります。3D の分割処理で使っていた連番ファイルと `R_screened_all.csv` も、この 2 ファイルへ
切り替えてください。3D の読み込み時に指定していた `index_col=0` は外します。旧形式や省略した
ファイルが残る場合があるため、今回の出力はサマリーの `outputs` で確認してください。

結果ファイルはすべて一時名に書いてから置換するので、最終名のファイルは完成しています。

### 機械可読な出力

**`--json-summary PATH`** は run を記述するオブジェクトを 1 つ書き出します。

| キー | 値 |
| --- | --- |
| `mode` | `pharm2d` または `pharm3d` |
| `backend` | 実際に動いたバックエンド。`cpu` か `gpu` で、`auto` にはならない |
| `library`, `out` | 与えられたままのパス |
| `n_total` | 読んだ行数 |
| `n_screened` | 通った行数。2D は 3 つのカットオフ、3D は `numMatch > 0` |
| `n_timeout`, `n_parse_error`, `n_error` | 失敗の種別ごとの行数。`ok` と `no_feature` のカウンタは無い |
| `n_chunks` | ライブラリを読んだチャンク数 |
| `elapsed_s` | run の実時間 |
| `outputs` | run が書いたすべてのファイル |
| `notes` | stderr にも出たもの。バックエンドのフォールバックなどを含む |

**`kagiana backends --json`** は `kagiana_version`, `python_version`, `platform`,
`rdkit_version` と、`cpu`（`available`, `default_jobs`, `start_method`）、`gpu`（`available`,
`reasons`, `torch_version`, `nvmolkit_version`, `cuda_version`, `device_count`, `device_names`）を
返します。GPU が使えない場合、`reasons` は最初の 1 つではなく理由をすべて並べます。

**`kagiana validate --json`** は `ok`, `errors` と `checks` を返します。`checks` は検査 1 件ごとの
オブジェクトで、`check`, `ok`, `detail` を持ちます。検査は `library`, `fdef`, `pharmacophore`,
`pharmacophore/fdef`, `params`, `sig_factory`, `query` で、必要な入力が与えられたものだけが走ります。

**`<out>_errors.jsonl`** は正常にスコアリングできなかった行ごとに JSON オブジェクトを 1 つ持ち、
キーは `chunk`、`row`（そのチャンク内での位置。0 から数える）、`SMILES`、`status`、`detail` です。
status が `ok` と `no_feature` の行は記録しません。また記録が 1 件も無かった run は、以前の run が
残したログを削除します。古いものが現在のものとして読まれないようにするためです。

## CLI リファレンス

```text
kagiana pharm2d   --library L.csv --query Q.csv --out R.csv --params params.json
                  [--fdef F.fdef]
                  [--tanimoto-cutoff F] [--dice-cutoff F] [--simpson-cutoff F] [--chunksize N]
                  [--jobs N] [--backend auto|cpu|gpu] [--no-all-rows]
                  [--resume] [--json-summary S.json] [--quiet]

kagiana pharm3d   --library L.csv --pharmacophore P.csv --out R.csv
                  [--fdef F.fdef]
                  [--large] [--chunksize N] [--no-all-rows]
                  [--conformers N] [--max-poses N] [--limit-upper F] [--limit-lower F]
                  [--timeout SEC] [--jobs N] [--max-pose-rmsd F]
                  [--backend auto|cpu|gpu] [--prefilter-rmsd F] [--prefilter-conformers N]
                  [--approximate-prefilter]
                  [--resume] [--json-summary S.json] [--quiet]

kagiana backends  [--json]
kagiana validate  --library L.csv [--fdef F.fdef] [--pharmacophore P.csv]
                  [--params P.json] [--query Q.csv] [--max-pose-rmsd F] [--json]

kagiana --version
kagiana <command> --help
```

データは出力 CSV へ、進捗は stderr へ行くので、呼び出す側はノイズを除かずに結果を解析できます。
`--json-summary` は件数、使ったバックエンド、生成したファイルを書き出します。

### 既定値

`pharm3d` は実績のある設定値を既定にしています。

| オプション | 既定値 | 意味 |
| --- | --- | --- |
| `--conformers` | 10 | 割り当てごとに要求する配座数 |
| `--max-poses` | 20 | `--conformers` を掛けた値が分子ごとの上限 |
| `--max-pose-rmsd` | 無効 | 採用する拘束付きポーズの RMSD 上限（Å） |
| `--limit-upper` | 1.5 | 各参照距離に足すオングストローム |
| `--limit-lower` | 0.5 | 各参照距離から引くオングストローム |
| `--timeout` | 10 | 拘束付き埋め込み段で 1 分子に許す秒数 |
| `--chunksize` | 1000000 | チャンクあたりの行数。`--large` のときだけ読まれる |
| `--approximate-prefilter` | 無効 | GPU の自由配座で近似棄却を許可する。見落としの可能性あり |
| `--prefilter-rmsd` | 1.5 | 近似棄却時に許容する自由配座の RMSD 上限（Å） |
| `--prefilter-conformers` | 20 | GPU バックエンド: プリフィルター用に 1 分子あたり生成する配座数 |

`--jobs` の既定は使用可能な全コア、`--backend` の既定は `auto`、`--fdef` の既定は RDKit が自身と
一緒にインストールする `BaseFeatures.fdef` です。それ以外のパス（ライブラリ、クエリ、特徴点、
params、出力）は必ず指定しなければなりません。未指定は入力エラーで、推測したり意図しない場所へ
書いたりはしません。

ワーカー数、チャンクの行数、ポーズ数、配座数は正の整数、タイムアウトは正の有限値を指定します。
距離の許容幅と RMSD のしきい値は 0 以上の有限値です。引数の誤りや列名の衝突があれば、
実行状態を変更する前に入力エラーを返します。入力ファイル、結果 CSV、診断ログ、JSON サマリーの
出力先が重ならないようにしてください。

### 終了コード

| コード | 意味 |
| --- | --- |
| 0 | run が完了した |
| 1 | 実行時の失敗 |
| 2 | 入力の誤り。ファイルがない、CSV や params が壊れている、`validate` が失敗した、明示的に指定したバックエンドが使えない |

run が完了したことは、すべてがスコアリングできたことを意味しません。個々の行は `status` 列と診断ログ
の中で単独に失敗します。終了コードが報告するのは run であって、行ではありません。

## 並列化とタイムアウト

両モードとも、各ワーカーをチャンク間で再利用します。未処理の分子があるときだけ必要数を起動し、
後続チャンクで処理対象が増えれば `--jobs` を上限に追加します。完了済みのチャンクだけを
再利用する場合、ワーカーは起動しません。

3D の重い部分は RDKit の C++ 層で動き、Python
レベルの割り込みが届かないため、距離幾何の埋め込みが収束しない分子をワーカーの内側から止めること
はできません。代わりに親が各分子の投入時刻を追跡し、`--timeout` を過ぎたら**ワーカーを強制終了**
して代替を起動します。実行は続き、その行は `timeout` となり、期限内に確定したポーズ数と
最良の RMSD を保持します。`numMatch > 0` ならヒット CSV にも残り、
`n_screened` と `n_timeout` の両方に数えます。

期限を過ぎてから完了した分子も timeout として報告します。遅れの原因が処理そのもの、ワーカーの
起動、親の読み取りのいずれであっても同じです。

**期限が及ぶ範囲。** `--timeout` は拘束付き埋め込み段に適用されます。GPU プリフィルターは対象外
です。バッチ全体の配座を 1 回のデバイス呼び出しで生成するため、その中に分子ごとの中断点を設ける
とバッチ処理の利点そのものを失います。設計と、これまでに間違えた経緯は
[docs/reliability.md](docs/reliability.md) にあります。

### 実測のスケーリング

表は実行時間の中央値（秒）と、括弧内に 1 秒あたりの処理行数を示します。各条件で CLI を 3 回
個別に起動し、起動から CSV の出力を終えて終了するまでを測りました。合成データは 8 種類の
SMILES からなる 50 行の繰り返しです。各 50 行のうち、3D の必要な特徴を持つのは 1 行です。
サンプルのクエリ、RDKit 既定の fdef、1 チャンク 5,000 行を使い、3D は `--large` で実行しました。
両方のマシンで測定中に別の処理も動いていました。

**Mac の CPU 並列性能**　macOS 27.0.1 arm64、論理 CPU 数 12、Python 3.11.17、RDKit 2026.09.2 で
50,000 行を処理しました。両モードともワーカー数を変えてもスコアは一致し、各 1,000 行がヒットしました。

| モード | `--jobs 1` | `--jobs 4` | `--jobs 12` |
| --- | --- | --- | --- |
| `pharm2d` | 18.222 (2743.9) | 7.514 (6654.1) | 6.883 (7264.2) |
| `pharm3d` | 19.298 (2591.0) | 6.988 (7155.4) | 6.167 (8107.9) |

```bash
python scripts/benchmark_cpu.py --rows 50000 --jobs 1 4 12 --repeats 3
```

**同じ Linux ホストでの CPU と GPU の比較**　論理 CPU を 4 個に制限し、4 ワーカーで実行しました。
GPU は他のプロセスも利用中の RTX PRO 6000 Blackwell 1 枚です。厳密判定では両モードとも CPU と GPU の
ヒット数、行順、スコア、状態が一致しました。3D の近似判定には
`--approximate-prefilter --prefilter-rmsd 1.5` を指定しました。

| 行数 | 2D CPU | 2D GPU | 3D CPU | 3D GPU | 3D GPU 近似 |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 0.676 (1478.7) | 2.883 (346.9) | 0.570 (1755.3) | 3.605 (277.4) | 3.480 (287.3) |
| 10,000 | 2.033 (4919.2) | 4.278 (2337.5) | 1.393 (7176.4) | 10.538 (948.9) | 10.472 (954.9) |
| 50,000 | 7.903 (6326.4) | 10.459 (4780.6) | 5.433 (9202.6) | 43.026 (1162.1) | 42.698 (1171.0) |
| 100,000 | 15.516 (6445.0) | 18.451 (5419.8) | 10.089 (9911.9) | 80.412 (1243.6) | 80.603 (1240.6) |

```bash
docker run --rm --network none --gpus "device=0" --cpuset-cpus=0-3 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONPATH=/verify/src \
  -v "$PWD:/verify:ro" -w /verify --entrypoint python kagiana:gpu \
  scripts/benchmark_cpu.py --compare-gpu --jobs 4 --repeats 3 --rows 1000 10000 50000 100000
```

測定したすべての規模で CPU が速く、同様の処理には 2D で `--backend cpu`、3D で既定設定を推奨します。
このデータでは近似判定による RMSD 棄却も見落としも 0 件でした。[検証状況](#検証状況) にある
しきい値 0 のテストでは見落としが生じています。多様な分子を含むライブラリでは性能が変わり得ます。

## 再開

`--resume` がスキップするのは、**この**入力と設定の組み合わせが完了として記録した分だけです。出力
ファイル自体はどの run が作ったかを語れないので、run は結果の隣の隠しディレクトリ
`.<stem>_state/` に小さな記録を残します。実行した入力、完了したチャンク、そして各チャンクの診断
です。

したがって別のライブラリを同じ出力先にスクリーニングすると、以前の結果の半分を引き継ぐのではなく
やり直します。チャンクが完了扱いになるのは、その診断と CSV のすべてがディスクに載ってからです。
行の内容を変えうる設定はすべてこの記録のキーに入るので、`--timeout` を下げたりバックエンドを
切り替えたりした場合は、再開ではなく再スクリーニングになります。

両モードとも実行中は、同じディレクトリにチャンク別のヒットと全行の CSV を保存します。
`--no-all-rows` で全行分は省略できます。中間ファイルと最終 CSV の両方が収まる空き容量が必要です。
中断後は完了済みのチャンクを順に再利用し、最終 CSV をファイルごとにアトミックに置換します。
完了後は中間 CSV を削除するため、その後に最終ファイルが欠けた場合は再計算します。
診断記録は次回の `--resume` 用に保持します。

## GPU 高速化

CUDA 経路は [nvMolKit](https://github.com/NVIDIA-BioNeMo/nvMolKit) を使います。nvMolKit はビルド
時の RDKit バージョンを固定します。

10 行のテスト用ライブラリでは、既定の判定で CPU と GPU の 2D スコアと 3D ヒットが
一致しました。合成データ 100,000 行までの比較は[実測のスケーリング](#実測のスケーリング)に掲載しています。

`pharm3d` の `--backend auto` は既定では CUDA を検出せず CPU を使います。自由配座の生成と
フィットには追加の時間がかかります。診断値 `best_rmsd` が必要なら `--backend gpu` を指定します。
3D で GPU を自動選択するのは `--approximate-prefilter` を指定した場合だけです。2D では
`auto` は常に GPU を優先します。GPU が利用できない場合、自動選択では理由を標準エラーに
出力して CPU を使い、`--backend gpu` を明示した場合は終了コード 2 で終了します。

`pharm3d` が CPU で動作するときは `--approximate-prefilter` を無視して厳密に判定します。
フラグを無視したことを標準エラーと JSON サマリーの `notes` に 1 回ずつ記録します。
`--quiet` でも JSON には残ります。このフラグだけを変更しても `--resume` で CPU の処理結果を再利用できます。

各モードがオフロードするもの:

- **2D** — ファーマコフォアフィンガープリントの構築は RDKit のグラフ処理なので CPU ワーカーに
  残り、GPU は全対 1 のビット比較を担います。nvMolKit に渡す前に 32 ビット境界までゼロで埋めます。
  API が入力に対応していない場合は理由を表示し、幅に応じたバッチで GPU 上の共通ビット数を数えます。
  CUDA の実行時エラーは呼び出し元に報告します。
- **3D** — 水素を追加する前の分子について、CPU で必要な特徴を照合します。特徴不足が確定した
  分子は GPU で配座を生成せず `no_feature` とします。残った候補の自由配座を GPU で生成し、
  最良の剛体フィットを `best_rmsd` に記録します。既定ではこの値にかかわらず CPU で拘束付き
  埋め込みを実行します。

両モードとも GPU を使うときは CUDA の状態を引き継がないよう CPU ワーカーを `spawn` で
起動します。3D の GPU 配座生成では ETKDGv3 のシードを 42 に固定します。バッチの構成が変わると
生成される配座も変わり得るため、再測定時は入力順、チャンクサイズ、デバイス、ソフトウェアの
バージョンを揃えてください。シードを固定しても GPU 最適化の数値にはわずかな差が生じるため、
近似判定のしきい値に非常に近い場合は棄却の結果が変わる可能性があります。

**近似判定はヒットを見落とす可能性があります。** 幾何による棄却は `--approximate-prefilter`
を指定した場合だけ有効です。生成した自由配座上で割り当てをすべて探索し、最良の RMSD が
`--prefilter-rmsd` を超えた行を `match=True`、`numMatch=0`、`stage=gpu_prefilter_reject`
とします。限られた自由配座では拘束付き埋め込みで見つかるポーズを見逃すことがあります。
配座数は `--prefilter-conformers` で増やせます。測定不能や探索予算切れの分子は両モードとも
CPU で判定します。近似判定の使用はサマリにも記録します。

## トラブルシューティング

**`pharm2d` で "distance bin not found" の `error` 行が多く出る。** これはライブラリ側の問題では
なく、RDKit の 2D signature factory の制約です。フィーチャ間の距離はフィーチャの*原子集合*の間で
測られるため、三角不等式が許さない距離の組が生じることがあり、factory は構築時にまさにその bin の
組み合わせを枝刈りします。bin を広げる、`n_maxpoint` を 2 に下げる、`skip_feature` で複数原子の
family を除く、のいずれでも減ります。エラーメッセージもこの 3 つを挙げます。既定の fdef は自前の
狭い fdef よりこれを踏みやすく、`Hydrophobe` のような多原子フィーチャ間で測った距離が、どのビンの
組み合わせにも収まらない三つ組を作りうるからです。

ライブラリの行がこれに当たった場合は印が付いて `<out>_errors.jsonl` に理由が残り、run は完走します。
**参照分子**が当たった場合は致命的で、スクリーニングの前に終了コード 2 になります。比較する相手が
残らないからです。`validate` は `query` 検査の失敗として報告するので、事前検査で捕まります。

**`--backend gpu` が終了コード 2 になる。** GPU 経路が使えません。`kagiana backends --json` で
理由を確認してください。CPU で処理するなら `--backend cpu` を使います。

**状態ディレクトリの衝突が報告される。** `--resume` が依存する隠しの記録は、出力パスから名前を
作ります。すでに自分のディレクトリがそこにある場合、kagiana は削除せず報告します。移動するか、
別の `--out` を選んでください。

**完了済みに見える仕事を `--resume` が再実行する。** 記録は入力と、行の内容を変えうるすべての設定を
キーにしています。ライブラリ・fdef・クエリ・マージン・期限・バックエンドのいずれかが変われば、
設計どおりやり直します。最終名のファイルは完成していますが、どの run が作ったかは語れません。

## 開発

```bash
uv pip install -e ".[dev]"
uv run pytest
uv run ruff check .
python scripts/check_readme_pair.py
```

[docs/reliability.md](docs/reliability.md) にタイムアウト・再開の記録・診断の設計があります。
この 3 つは 3 つの設計ではなく 1 つの設計です。

## ロードマップ

次のマイルストーンでは、ヒット分子のポーズを 3D クエリに重ね合わせて SDF に出力する予定です。
スクリーニング後にポケット内での結合様式や立体衝突を確認できるようにします。

## コントリビュート

Issue と Pull Request を歓迎します。環境構築、CI が走らせる検査、テスト方針は
[CONTRIBUTING.md](CONTRIBUTING.md) にあります。初めての人がつまずきやすい規則が 2 つあります。

- **2 つの README は同時に変更します。** `scripts/check_readme_pair.py` が見出しの構成、コード
  ブロック中のコマンド、リンク、表の数値を比較し、CI がこれを実行します。
- **現行の挙動を主張するテストは契約です。** 変更でテストが落ちたら、挙動とテストのどちらが誤りかを
  決め、どちらなのかをコミットメッセージに書いてください。

## 検証状況

CPU 経路はテストで覆われ、CI では Ubuntu と macOS の Python 3.11 から 3.13 で動き、実データでも、
CPU のコンテナイメージの中でも動かしています。

NVIDIA RTX PRO 6000 Blackwell Server Edition 1 枚（compute capability 12.0、ドライバ
595.112.07）で GPU テスト 8 件がすべて成功しました。Python 3.12.3、nvMolKit 0.7.0、
torch 2.11.0+cu128、RDKit 2026.03.6 を使用し、nvMolKit の類似度カーネルと
代替処理の GPU popcount の両方を確認しました。同じ入力と設定で近似判定を 2 回独立に実行し、
棄却対象が一致し、測定した RMSD の差が 0.0001 Å 以内に収まることを確認しました。

| 確認項目 | 結果 |
| --- | --- |
| 2D スコアの最大絶対差 | 0 |
| 既定の判定で CPU と GPU の両方が検出した 3D ヒット数 | 4 |
| 既定の判定で `match` または `numMatch` が異なる行数 | 0 |
| `--approximate-prefilter --prefilter-rmsd 0` で幾何判定により棄却した行数 | 5 |
| popcount で PyTorch が追加確保したテンソルのピークメモリ（MiB） | 65.6 |

比較には `tests/data/library.csv` の 10 行を使いました。しきい値 0 は棄却を意図的に起こす
テスト用の設定で、CPU のヒットを見落とすことがあります。メモリの測定には 1 行 6,396 バイトの
ビット列を 4,197 行使い、測定開始時からのテンソル割り当ての増分を記録しました。GPU 全体の
使用量には、このほかに CUDA コンテキストなどのメモリも含まれます。

CUDA 対応ホストのリポジトリ直下で実行し、`backends` で GPU が利用可能なことと、
8 件すべてがスキップされずに実行されたことを確認してください。

```bash
docker build -f docker/Dockerfile.gpu -t kagiana:gpu .
docker run --rm --gpus "device=0" kagiana:gpu backends --json
docker build -t kagiana:gpu-test - <<'EOF'
FROM kagiana:gpu
RUN python -m pip install pytest
EOF
docker run --rm --network none --gpus "device=0" -v "$PWD:/verify:ro" -w /verify \
  -e PYTHONPATH=/verify/src --entrypoint python kagiana:gpu-test \
  -m pytest -p no:cacheprovider -m gpu -s -rs tests/test_gpu.py tests/test_gpu2d_device.py
```

## ライセンス

Apache-2.0。[LICENSE](LICENSE) を参照してください。
