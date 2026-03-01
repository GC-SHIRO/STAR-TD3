### IROS 2026 Submission 
### STAR-TD3: patiotemporal Attention and Recurrent Offline RL for Partially-Observable Vision-Based UAV Landing
This supplementary code package provides the core implementation of STAR-TD3, including model evaluation, model training, and ablation experiment.


### Usage

1. Clone the repo


2. Train the model

   ```
   cd STAR-TD3
   python TD3_offline.py --data_path ... --ckpt_dir ...
   ```

3. Test the model

   ```
   cd STAR-TD3
   python evaluate_iros.py 
   ```

4. Processing the data

   ```
   cd STAR-TD3
   python analyze_eval_results.py
   ```


### Main Content


```
TD3_offline.py             # Related to most of the content in the "Method" section of the paper.
TD3_offline_ablation.py    # Related to the ablation experiment of the paper.
landing_env.py             # Configuration file for the environment.
landing_env_listen.py      # Configuration file for collecting expert datasets
evaluate_iros.py           # Used for conducting experiments.
analyze_eval_results.py    # Used to process data generated from experiments
```

Note: This appendix includes core implementation files only. The complete codebase will be released upon paper acceptance.