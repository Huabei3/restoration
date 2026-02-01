# python scripts/eval.py \
#     --config configs/opir_all_in_one.yaml \
#     --checkpoint /determined/alluxio/qinbeijia/image_restoration1/outputs/opir_all_in_one/ckpt_step_25000_loss_0.0809.pt \
#     --debug --debug-save 3



python scripts/eval.py \
    --config configs/opir_all_in_one.yaml \
    --checkpoint /determined/alluxio/qinbeijia/image_restoration2/outputs/opir_all_in_one/overfit/ckpt_step_5000_loss_0.0605.pt \
    --overfit-check True


# python scripts/eval.py \
#     --config configs/opir_all_in_one.yaml \
#     --checkpoint /determined/alluxio/qinbeijia/image_restoration2/outputs/opir_all_in_one/overfit/ckpt_step_5000_loss_0.0605.pt \
#     --overfit-check False