# KL_Proj_Teacher

PyTorch implementation of **A KL-Projected Teacher Can Be Better for On-Policy Self-Distillation**.

KPT samples from the ordinary prompt, scores that same response under two contexts with the current model, and fits a detached soft target. A response shares one interpolation coefficient across all of its token positions. The matched OPSD control uses the full privileged proposal.
