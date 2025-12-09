cd ../src/
DATAPATH=/home/xuzhengrui/data/KuaiRand-1K/data
# DATAPATH=/home/xuzhengrui/data/Tenrec/data
dataset=Kuairand
lossname=MSELoss
savepath="./checkpoint/"
model=UMER

CUDA_VISIBLE_DEVICES=0 python main.py --dataset ${dataset} --data_path ${DATAPATH} --lossname ${lossname} --model ${model} --save_path ${savepath} --umnn 