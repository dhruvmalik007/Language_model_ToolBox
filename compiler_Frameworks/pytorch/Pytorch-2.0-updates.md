## [Pytorch 2.0  Major updates](https://pytorch.org/get-started/pytorch-2-x/):-->


![image](https://pytorch.org/wp-content/uploads/2025/01/pytorch-2.0-img4.jpg)

1. Graph Acquisition: 
    - TorchDynamo + AOTAutograd
    - ATen/ Prim IR.
    - Graph compilation across custom backend setup (XLA, ROCm, AWS inferencia and other backends for the different CPU/ GPU architecture).

2. Challenges being faced for the Pytorch optimisation:
    - close to 2000 operators for representing the floating point tensor operations.


3. Distributed Parallel training:
    - checking AMP precision.
        - Distributed Data Parallel (DDP) training.
        - FSDP (Fully Sharded Data Parallel) training.
4. Oversimplification of the backend IR's (meaning the reduction in the level of operators  accessible for the frontend API  setup)


**potential awesome new features** 

1. Mixture of Backends interface:
    - possibility of delegating the graph compiled to be composed of te multiple subgraphs being trained / compiled across the different GPU/CPU backends. 