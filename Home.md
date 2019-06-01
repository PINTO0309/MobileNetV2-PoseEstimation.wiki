Welcome to the MobileNetV2-PoseEstimation wiki!

```console
python3 tf_pose/train2.py \
--model=mobilenet_v2_1.4 \
--datapath=dataset/annotations/ \
--imgpath=dataset/ \
--batchsize=1 \
--gpus=1 \
--max-epoch=1 \
--lr=0.001 \
--quant-delay=0
```