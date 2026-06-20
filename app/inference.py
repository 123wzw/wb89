import os
import numpy as np
from typing import Optional, Tuple
import onnxruntime as ort


class ExpressionSwapModel:
    def __init__(self, model_path: Optional[str] = None, use_gpu: bool = False):
        self.model_path = model_path
        self.use_gpu = use_gpu
        self.session = None
        self.input_names = []
        self.output_names = []
        self.use_mock = False
        
        self._load_model()

    def _load_model(self):
        if self.model_path and os.path.exists(self.model_path):
            try:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.use_gpu else ['CPUExecutionProvider']
                self.session = ort.InferenceSession(self.model_path, providers=providers)
                
                self.input_names = [input.name for input in self.session.get_inputs()]
                self.output_names = [output.name for output in self.session.get_outputs()]
                
                print(f"Model loaded successfully from {self.model_path}")
                print(f"Inputs: {self.input_names}")
                print(f"Outputs: {self.output_names}")
            except Exception as e:
                print(f"Failed to load model: {e}")
                print("Falling back to mock inference mode")
                self.use_mock = True
        else:
            print(f"Model file not found at {self.model_path}")
            print("Running in mock inference mode")
            self.use_mock = True

    def _mock_inference(self, target_tensor: np.ndarray, source_tensor: np.ndarray) -> np.ndarray:
        target = target_tensor.squeeze().transpose(1, 2, 0)
        source = source_tensor.squeeze().transpose(1, 2, 0)
        
        alpha = 0.6
        result = alpha * source + (1 - alpha) * target
        
        result = np.transpose(result, (2, 0, 1))
        result = np.expand_dims(result, axis=0)
        
        return result.astype(np.float32)

    def infer(self, target_tensor: np.ndarray, source_tensor: np.ndarray) -> np.ndarray:
        if self.use_mock:
            return self._mock_inference(target_tensor, source_tensor)
        
        try:
            input_feed = {}
            
            if len(self.input_names) >= 2:
                input_feed[self.input_names[0]] = target_tensor
                input_feed[self.input_names[1]] = source_tensor
            elif len(self.input_names) == 1:
                combined = np.concatenate([target_tensor, source_tensor], axis=1)
                input_feed[self.input_names[0]] = combined
            else:
                raise ValueError("Model has no inputs")
            
            outputs = self.session.run(self.output_names, input_feed)
            
            if len(outputs) > 0:
                return outputs[0]
            else:
                raise ValueError("Model returned no outputs")
                
        except Exception as e:
            print(f"Inference error: {e}")
            print("Falling back to mock inference")
            return self._mock_inference(target_tensor, source_tensor)

    def get_input_shape(self) -> Optional[Tuple[int, ...]]:
        if self.session and len(self.input_names) > 0:
            return self.session.get_inputs()[0].shape
        return None


def get_model(model_dir: str = "models", use_gpu: bool = False) -> ExpressionSwapModel:
    model_files = [f for f in os.listdir(model_dir) if f.endswith('.onnx')] if os.path.exists(model_dir) else []
    
    if model_files:
        model_path = os.path.join(model_dir, model_files[0])
        print(f"Found model: {model_path}")
        return ExpressionSwapModel(model_path=model_path, use_gpu=use_gpu)
    else:
        print("No ONNX model found in models directory")
        return ExpressionSwapModel(model_path=None, use_gpu=use_gpu)
