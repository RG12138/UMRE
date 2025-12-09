cd ../src/

DATAPATH="/home/xuzhengrui/data/KuaiRand-1K/data"
dataset="Kuairand"
savepath="./checkpoint/"

declare -a lossnames=("MSELoss")
declare -a models=("LR" "MLP" "UMER")
declare -a umnn_flags=("" "--umnn")  # 空表示 False，不加参数；--umnn 表示 True

for model in "${models[@]}"; do
    for lossname in "${lossnames[@]}"; do
        for umnn_flag in "${umnn_flags[@]}"; do
            python main.py --dataset "$dataset" --data_path "$DATAPATH" --lossname "$lossname" --model "$model" --save_path "$savepath" $umnn_flag
        done
    done
done