# Fused Event IDs and Field Sparsity in a Toy Action Log

On synthetic multi-field action sequences, fusing more fields into one event ID first helps and then hurts simple count models, because irrelevant fields make most fused IDs unseen, while the single driving field stays easy to find.

Inspired by Pang et al., SAGA: Structure-Attended Generative Action Embedding Model that encodes Multi-Surface User Action Sequences (arXiv:2608.15429). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/fused-event-id-sparsity-toy-5429/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Training pairs, small set (count) | 4750 |
| Training pairs, large set (count) | 47500 |
| True generator floor NLL (nats) | 1.8888 |
| No-context reference NLL (nats) | 2.4605 |
| Fused ID of first 3 fields, small set NLL (nats) | 2.0947 |
| Fused ID of all 7 fields, small set NLL (nats) | 2.4643 |
| Fused ID of all 7 fields, large set NLL (nats) | 2.4527 |
| Unseen test IDs, all 7 fields, small set (fraction) | 0.8958 |
| Unseen test IDs, all 7 fields, large set (fraction) | 0.3788 |
| Surface field alone, small set NLL (nats) | 1.8963 |
| Single field that lowers NLL the most | surface |
| NLL drop from top field vs no context (nats) | 0.5642 |

- With 250 training users, fusing the first three fields (product, interaction, surface) into one ID gave a held-out NLL of 2.095 nats, compared with 2.460 for no context and a true generator floor of 1.889.
- At that size, fusing all seven fields left 90% of test IDs unseen in training, and NLL rose to 2.464 nats, about the same as using no context at all.
- With 2500 training users, the three-field ID reached 1.923 nats and the unseen share for all seven fields fell to 38%, but the seven-field NLL was still 2.453 nats.
- Looking at one field at a time, the surface field alone lowered NLL by 0.5642 nats and the product field by 0.0781. The four noise fields each changed it slightly in the wrong direction (between -0.0068 and -0.0020).

## Limits

- This is a toy illustration on synthetic data the code generates. It is not the researcher's data and says nothing about real action logs.
- Each setting was run once with fixed seeds, so there is no measure of run-to-run variation.
- The model is a simple smoothed count model. It is not a test of the paper's method or a comparison with any number in the paper.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
