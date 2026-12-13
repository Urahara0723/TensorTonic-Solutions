def linear_lr(step: int, total_steps: int, initial_lr: float, final_lr: float = 0.0, warmup_steps: int = 0) -> float:
    """
    Returns the learning rate as a float.
    """
    if warmup_steps > 0 and step < warmup_steps:
      Lr_t = (initial_lr*step)/warmup_steps
    elif warmup_steps <= step < total_steps:
      Lr_t = initial_lr + ((step - warmup_steps)*(final_lr - initial_lr))/(total_steps - warmup_steps )
    else:
      Lr_t = final_lr
      
    return Lr_t