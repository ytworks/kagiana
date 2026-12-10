# Example inputs / サンプル入力

A complete, runnable set of inputs for the commands in the [English README](../README.md) /
[日本語 README](../README.ja.md). Ten molecules, so a run finishes in under a second.

[英語 README](../README.md) / [日本語 README](../README.ja.md) のコマンドをそのまま実行できる
入力一式です。10 分子なので 1 秒以内に終わります。

| File | Used by | Contents |
| --- | --- | --- |
| `library.csv` | `--library` | 10 molecules, columns `ID`, `SMILES`, `vendor_note` |
| `reference.csv` | `pharm2d --query` | The reference molecule; only the first row is read |
| `pharmacophore.csv` | `pharm3d --pharmacophore` | Three feature points: Donor, Acceptor, Aromatic |
| `params.json` | `pharm2d --params` | Signature parameters and the three cutoffs |

There is no fdef here, and none is needed: without `--fdef` a run uses the feature definitions
RDKit installs with itself. `params.json` has distance bins wide enough for those definitions —
narrower bins cannot sign the reference ligand once multi-atom families are in play, which the
README explains under Troubleshooting.

`LIB-007` is not a valid SMILES, and that is deliberate: it is there so a first run shows the
`parse_error` path, with the row reported in `<out>_errors.jsonl` and the run still exiting 0.

With these inputs `pharm2d` passes 3 of the 10 molecules and `pharm3d` passes 4, and the only row
in either diagnostic log is `LIB-007`.

fdef は入っていません。必要ないからです。`--fdef` を指定しなければ、RDKit が自身と一緒に
インストールする特徴定義を使います。`params.json` の距離ビンはその定義に合わせて広く取ってあります。
多原子 family が絡むと、狭いビンでは参照分子のシグネチャが作れません。README のトラブル
シューティングに説明があります。

`LIB-007` が SMILES として壊れているのは意図的です。`parse_error` の経路（理由は
`<out>_errors.jsonl`、run 自体は終了コード 0）を最初の実行で見せるために入れています。

この入力では `pharm2d` が 10 分子中 3 件、`pharm3d` が 4 件を通し、どちらの診断ログにも `LIB-007`
の 1 行しか現れません。
