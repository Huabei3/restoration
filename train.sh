# python scripts/train.py --config configs/opir_all_in_one.yaml --resume outputs/opir_all_in_one/ckpt_20000.pt --amp


python scripts/train.py --config configs/opir_all_in_one_overfit.yaml --overfit-check True
