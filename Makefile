
seq_len = 5
short_horizon = 10
mid_horizon = 50
long_horizon = 100




eval_cyclic:
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-101143.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-012948.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-122456.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-204313.pt
	#python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261203-042417.pt


eval_range:
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-101213.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-075201.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-135323.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-163844.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-185256.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-210717.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-232219.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-013530.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-034751.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-055845.pt
	

eval_tune:
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-101153.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-220332.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-073803.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-141115.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-200010.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261203-012758.pt
	#python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261203-062503.pt



eval_vae_no_warmup:
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-101133.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-230441.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-091746.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-162424.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-225842.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261130-120344.pt


eval_vae:
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-101203.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261201-230419.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-091819.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-162435.pt
	python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261202-230255.pt
	#python -m experiments.eval_slim --verbose --checkpoint_path artifacts_dev/tdlgm/checkpoint_epochbest_20261203-050431.pt




seed_base = python -m experiments.main --verbose --horizon $(short_horizon) --seq_len $(seq_len) --epochs 100 --skip_connection

tune_seed_conf = $(seed_base) --hidden_dim 64 --beta 0.278 --batch_size 16 --learning_rate 0.00041 --layers 3
range_seed_conf = $(seed_base) --hidden_dim 32 --beta 0.265 --batch_size 64 --learning_rate 0.0004 --layers 2
cyclic_seed_conf = $(seed_base) --hidden_dim 64 --beta 0.246 --batch_size 15 --learning_rate 0.0001 --kl_cycle_epochs 15 --kl_cycle_ratio 0.278 --layers 5 
vae_seed_conf = $(seed_base) --hidden_dim 16 --beta 0.393 --batch_size 16 --learning_rate 0.001 --layers 4
vae_no_warmup_seed_conf = $(seed_base) --hidden_dim 16 --beta 0.393 --batch_size 16 --learning_rate 0.001 --layers 4


_: tune vae vae_no_warmup range cyclic_vae


main:
	python -m experiments.main --verbose --horizon 10 --batch_size 64 --hidden_dim 32 --layers 2 --epochs 50 --beta 0.4 --learning_rate 0.001 --skip_connection

vae_test:
	python -m experiments.main --verbose --horizon 10 --batch_size 64 --hidden_dim 32 --layers 2 --epochs 50 --beta 0.4 --learning_rate 0.01 --vae_baseline --skip_connection


ranged_test:
	python -m experiments.main --verbose --horizon 10 --batch_size 64 --hidden_dim 32 --layers 2 --epochs 50 --beta 0.4 --learning_rate 0.01 --range --skip_connection


seed: tune_seed vae_seed range_seed vae_no_warmup_seed cyclic_seed


cyclic_seed: folder
	sleep 10
	$(cyclic_seed_conf) --seed 1 2>&1 | tee results/cyclic/seed1.log
	$(cyclic_seed_conf) --seed 2 2>&1 | tee results/cyclic/seed2.log
	$(cyclic_seed_conf) --seed 3 2>&1 | tee results/cyclic/seed3.log
	$(cyclic_seed_conf) --seed 4 2>&1 | tee results/cyclic/seed4.log
	$(cyclic_seed_conf) --seed 5 2>&1 | tee results/cyclic/seed5.log
	$(cyclic_seed_conf) --seed 6 2>&1 | tee results/cyclic/seed6.log
	$(cyclic_seed_conf) --seed 7 2>&1 | tee results/cyclic/seed7.log
	$(cyclic_seed_conf) --seed 8 2>&1 | tee results/cyclic/seed8.log
	$(cyclic_seed_conf) --seed 9 2>&1 | tee results/cyclic/seed9.log
	$(cyclic_seed_conf) --seed 10 2>&1 | tee results/cyclic/seed10.log

tune_seed: folder
	sleep 20
	$(tune_seed_conf) --seed 1 2>&1 | tee results/tune/seed1.log
	$(tune_seed_conf) --seed 2 2>&1 | tee results/tune/seed2.log
	$(tune_seed_conf) --seed 3 2>&1 | tee results/tune/seed3.log
	$(tune_seed_conf) --seed 4 2>&1 | tee results/tune/seed4.log
	$(tune_seed_conf) --seed 5 2>&1 | tee results/tune/seed5.log
	$(tune_seed_conf) --seed 6 2>&1 | tee results/tune/seed6.log
	$(tune_seed_conf) --seed 7 2>&1 | tee results/tune/seed7.log
	$(tune_seed_conf) --seed 8 2>&1 | tee results/tune/seed8.log
	$(tune_seed_conf) --seed 9 2>&1 | tee results/tune/seed9.log
	$(tune_seed_conf) --seed 10 2>&1 | tee results/tune/seed10.log

vae_seed: folder
	sleep 30
	$(vae_seed_conf) --seed 1 2>&1 | tee results/vae/seed1.log
	$(vae_seed_conf) --seed 2 2>&1 | tee results/vae/seed2.log
	$(vae_seed_conf) --seed 3 2>&1 | tee results/vae/seed3.log
	$(vae_seed_conf) --seed 4 2>&1 | tee results/vae/seed4.log
	$(vae_seed_conf) --seed 5 2>&1 | tee results/vae/seed5.log
	$(vae_seed_conf) --seed 6 2>&1 | tee results/vae/seed6.log
	$(vae_seed_conf) --seed 7 2>&1 | tee results/vae/seed7.log
	$(vae_seed_conf) --seed 8 2>&1 | tee results/vae/seed8.log
	$(vae_seed_conf) --seed 9 2>&1 | tee results/vae/seed9.log
	$(vae_seed_conf) --seed 10 2>&1 | tee results/vae/seed10.log


range_seed: folder
	sleep 40
	$(range_seed_conf) --seed 1 2>&1 | tee results/range/seed1.log
	$(range_seed_conf) --seed 2 2>&1 | tee results/range/seed2.log
	$(range_seed_conf) --seed 3 2>&1 | tee results/range/seed3.log
	$(range_seed_conf) --seed 4 2>&1 | tee results/range/seed4.log
	$(range_seed_conf) --seed 5 2>&1 | tee results/range/seed5.log
	$(range_seed_conf) --seed 6 2>&1 | tee results/range/seed6.log
	$(range_seed_conf) --seed 7 2>&1 | tee results/range/seed7.log
	$(range_seed_conf) --seed 8 2>&1 | tee results/range/seed8.log
	$(range_seed_conf) --seed 9 2>&1 | tee results/range/seed9.log
	$(range_seed_conf) --seed 10 2>&1 | tee results/range/seed10.log


vae_no_warmup_seed:
	$(vae_no_warmup_seed_conf) --seed 1 2>&1 | tee results/vae_no_warmup/seed1.log
	$(vae_no_warmup_seed_conf) --seed 2 2>&1 | tee results/vae_no_warmup/seed2.log
	$(vae_no_warmup_seed_conf) --seed 3 2>&1 | tee results/vae_no_warmup/seed3.log
	$(vae_no_warmup_seed_conf) --seed 4 2>&1 | tee results/vae_no_warmup/seed4.log
	$(vae_no_warmup_seed_conf) --seed 5 2>&1 | tee results/vae_no_warmup/seed5.log
	$(vae_no_warmup_seed_conf) --seed 6 2>&1 | tee results/vae_no_warmup/seed6.log
	$(vae_no_warmup_seed_conf) --seed 7 2>&1 | tee results/vae_no_warmup/seed7.log
	$(vae_no_warmup_seed_conf) --seed 8 2>&1 | tee results/vae_no_warmup/seed8.log
	$(vae_no_warmup_seed_conf) --seed 9 2>&1 | tee results/vae_no_warmup/seed9.log
	$(vae_no_warmup_seed_conf) --seed 10 2>&1 | tee results/vae_no_warmup/seed10.log


range: range_0.1 range_0.05 range_0.2 range_0.3 range_0.01

range_0.1:
	sleep 1
	python -m experiments.main --verbose --tune --range --range_bound --spread 0.1 --horizon $(short_horizon) --seq_len $(seq_len)  --scrabbled_y 2>&1 | tee results/range/range_0.1.log

range_0.05:
	sleep 10
	python -m experiments.main --verbose --tune --range --range_bound --spread 0.05 --horizon $(short_horizon) --seq_len $(seq_len)  --scrabbled_y 2>&1 | tee results/range/range_0.05.log

range_0.2:
	sleep 30
	python -m experiments.main --verbose --tune --range --range_bound --spread 0.2 --horizon $(short_horizon) --seq_len $(seq_len)  --scrabbled_y 2>&1 | tee results/range/range_0.2.log

range_0.3:
	sleep 40
	python -m experiments.main --verbose --tune --range --range_bound --spread 0.3 --horizon $(short_horizon) --seq_len $(seq_len)  --scrabbled_y 2>&1 | tee results/range/range_0.3.log

range_0.01:
	sleep 50
	python -m experiments.main --verbose --tune --range --range_bound --spread 0.01 --horizon $(short_horizon) --seq_len $(seq_len)  --scrabbled_y 2>&1 | tee results/range/range_0.01.log



folder:
	mkdir -p results/tune
	mkdir -p results/upper
	mkdir -p results/lower
	mkdir -p results/range
	mkdir -p results/vae_no_warmup
	mkdir -p results/vae
	mkdir -p results/cyclic



