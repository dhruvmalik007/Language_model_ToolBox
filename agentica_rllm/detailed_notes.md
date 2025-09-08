## DeepCoder RLLM implementation strategy: 
- Distilled from the Qwen 14b via distributed RL techniques.
- Has better performance from other reasoning RL trained models (DeepScaleR, AreaL, Light-R1, DAPO, etc...). 


Innovation on the reinforcement learning side
- DAPO:
    - takes the GRPO algorithm technique but increases the generation of verifiable rewards by:
        - By integrating insights by dynamic sampling and clipping of the states for the rewards using [DAPO etal](https://arxiv.org/pdf/2503.14476).
        
        - Resolves the challenges like the loss of entropy during the training, remaining in the trust region of the original LLM model.

    - Provides iterative learning on the shorter context length and then generalizing in the longer context length models.
        - Thus increasing the performance window (for short models like 1.5B from 8k to 24k models).
    
## Datasets evaluation:
    - Analyzing across the different wordbench (LCB, AIME2024  and various other  competitive programming competitions for the given diverse range  of difficulty of problems) .


## System optimisations:
    - Post Training:
        - Optimizing the pipeline (developed by Verl) by optimizing the sample <> trainer <> reward workflow via better scheduling algorithm (will be explained in the given implementation).
        
        - in the inferrenceing frameworks like vLLM / SGLang have significant issues causing them to straggle  due to concurrency issues in pipelines.
        
        - **Solution**: Using the "one-off pipeline" which tries to synchronise the above workflow by skipping the trainer <> reward for the first loop but then continuing the later stages , thus making it "chaining effect" in training pipeline and thus creating efficient scheduling.

