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
| `features.fdef` | `--fdef` | Six features over five families |

Two things in here are deliberate, not mistakes.

- **`LIB-007` is not a valid SMILES.** It is there so a first run shows the `parse_error` path: the
  row is reported with a reason in `<out>_errors.jsonl` and the run still exits 0.
- **`features.fdef` is small on purpose.** It is enough to run the examples, not enough for real
  work. RDKit ships a fuller one; the README says how to find it.

With these inputs, `pharm2d` passes 2 of the 10 molecules and `pharm3d` passes 4. Two of the 2D
rows come back as `error` with "distance bin not found", which is a known limitation of RDKit's 2D
signature factory rather than a problem with the inputs — see Troubleshooting in the README.

この 2 点は意図的なものです。`LIB-007` は SMILES として壊れており、`parse_error` の経路
（理由は `<out>_errors.jsonl`、run 自体は終了コード 0）を最初の実行で見せるために入れています。
`features.fdef` はサンプルを動かすのに足る最小限で、実務にはより網羅的なものが必要です。RDKit が
同梱しているものの探し方は README にあります。

この入力では `pharm2d` が 10 分子中 2 件、`pharm3d` が 4 件を通します。2D では 2 行が
"distance bin not found" の `error` になりますが、これは入力の問題ではなく RDKit の 2D signature
factory の既知の制約です。README のトラブルシューティングを参照してください。
