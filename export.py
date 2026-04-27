"""
export.py
Export trained DQN model (policy_net) to TorchScript or ONNX format for production inference.
Usage:
    python export.py [--format {torchscript,onnx}] [--output OUTPUT_PATH] [--opset OPSET] [--model MODEL_PATH]
Examples:
    python export.py --format onnx
    python export.py --format torchscript --output my_model.pt --model checkpoints/snake_dqn_ep5000.pth
"""
import os
import argparse
import torch
import numpy as np
from agent import DQNAgent
from config import config


def export_torchscript(agent, example_input, output_path):
    """Export TorchScript model using torch.jit.trace"""
    try:
        traced_model = torch.jit.trace(agent.policy_net, example_input)
        traced_model.save(output_path)
        print(f"TorchScript model exported to: {output_path}")
        with torch.no_grad():
            test_output = traced_model(example_input)
        print(f"   Test output shape: {test_output.shape}")
    except Exception as e:
        print(f"TorchScript export failed: {e}")
        raise


def export_onnx(agent, example_input, output_path, opset_version=14):
    """Export ONNX model using torch.onnx.export"""
    try:
        torch.onnx.export(
            agent.policy_net,
            example_input,
            output_path,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            },
            opset_version=opset_version,
            do_constant_folding=True,
            export_params=True,
            verbose=False
        )
        print(f"ONNX model exported to: {output_path}")
    except Exception as e:
        print(f"ONNX export failed: {e}")
        raise

    # Optional validation
    try:
        import onnxruntime as ort
    except ImportError:
        print("   Warning: onnxruntime not installed, cannot validate ONNX model. Recommended: pip install onnxruntime")
        return

    try:
        ort_session = ort.InferenceSession(output_path)
        # Ensure input is numpy float32 on CPU
        test_input = example_input.cpu().numpy().astype(np.float32)
        outputs = ort_session.run(None, {'input': test_input})
        print(f"   ONNX Runtime validation passed, output shape: {outputs[0].shape}")
    except Exception as e:
        print(f"   Warning: ONNX Runtime validation failed: {e}")


def prepare_agent_and_example(export_config, model_path):
    """Create agent, load weights, construct example input, return (agent, example_input)"""
    agent = DQNAgent(export_config)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file does not exist: {model_path}")

    # Load safely with weights_only=True
    state_dict = torch.load(model_path, map_location='cpu', weights_only=True)

    adapted_state_dict = DQNAgent.adapt_state_dict_keys(state_dict, agent.policy_net)
    agent.policy_net.load_state_dict(adapted_state_dict)
    agent.policy_net.eval()

    if export_config['network_type'] == 'fc':
        input_dim = agent.effective_input_channels * export_config['grid_size'] * export_config['grid_size']
        example_input = torch.randn(1, input_dim)
    else:
        example_input = torch.randn(
            1,
            agent.effective_input_channels,
            export_config['grid_size'],
            export_config['grid_size']
        )

    # Print network structure info (brief prompt only)
    print(f"Model input shape: {tuple(example_input.shape)}")
    print("Network architecture:")
    print(agent.policy_net)

    return agent, example_input


def main():
    parser = argparse.ArgumentParser(description="Export DQN model to TorchScript or ONNX")
    parser.add_argument('--format', type=str, default='torchscript',
                        choices=['torchscript', 'onnx'],
                        help='Export format (torchscript or onnx)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path (auto-generated if not specified)')
    parser.add_argument('--opset', type=int, default=14,
                        help='ONNX opset version (only valid for onnx)')
    parser.add_argument('--model', type=str, default=None,
                        help='Model file path to export (default uses config["final_model_file"] in save_dir)')
    args = parser.parse_args()

    save_dir = config.get('save_dir', 'checkpoints')
    # Determine model path
    if args.model is not None:
        model_path = args.model
    else:
        model_filename = config.get('final_model_file', 'snake_dqn_final.pth')
        model_path = os.path.join(save_dir, model_filename)

    export_config = config.copy()
    export_config['use_compile'] = False  # Disable compilation during export to avoid compatibility issues

    agent, example_input = prepare_agent_and_example(export_config, model_path)

    if args.output is None:
        if args.format == 'torchscript':
            output_path = os.path.join(save_dir, 'snake_rl_ts.pt')
        else:
            output_path = os.path.join(save_dir, 'snake_rl.onnx')
    else:
        output_path = args.output

    # If file already exists, ask whether to overwrite
    if os.path.exists(output_path):
        response = input(f"File {output_path} already exists, overwrite? (y/N): ")
        if response.lower() != 'y':
            print("Operation cancelled.")
            return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if args.format == 'torchscript':
        export_torchscript(agent, example_input, output_path)
    else:
        export_onnx(agent, example_input, output_path, opset_version=args.opset)


if __name__ == "__main__":
    main()
