from transformers import TrainerCallback

class CustomLoggingCallback(TrainerCallback):
    """Custom callback to log training metrics."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        _ = logs.pop("total_flos", None)
        if state.is_local_process_zero:
            print(f"Step {state.global_step}: Loss: {logs.get('loss', 'N/A')}")
