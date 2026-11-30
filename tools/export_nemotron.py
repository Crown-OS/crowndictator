"""Export nvidia/nemotron-speech-streaming-en-0.6b to ONNX for crowndictator.

The export makes three graphs:

* ``encoder.onnx``: one cache-aware streaming step. All streaming state is
  explicit tensor inputs and outputs. Zero-filled states are the start state.
* ``decoder.onnx``: one step of the LSTM prediction network.
* ``joint.onnx``: the joint network, with log-softmax.

Usage::

    python -I tools/export_nemotron.py OUTPUT_DIRECTORY

The script also writes ``config.json``, ``vocab.txt``, int8 and fp16
variants, and parity fixtures in ``OUTPUT_DIRECTORY/parity``. It stops with
an error if the ONNX graphs do not give the same transcript as Transformers.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from huggingface_hub import snapshot_download
from torch import nn
from transformers import AutoModelForRNNT, AutoProcessor
from transformers.audio_utils import load_audio

MODEL_ID = "nvidia/nemotron-speech-streaming-en-0.6b"
NUM_LOOKAHEAD_TOKENS = 1
PARITY_AUDIO_URL = (
    "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/obama.mp3"
)
PARITY_AUDIO_SECONDS = 15
OPSET = 18


class StreamingEncoderStep(nn.Module):
    """One cache-aware encoder step over the weights of the Transformers model.

    Each causal subsampling Conv2d sees ``left_pad_init`` zero frames before
    the first chunk and ``left_pad`` cached frames before each later chunk.
    The first chunk has an odd number of frames at each stage and later chunks
    have an even number, so the frame count selects the left context.
    """

    def __init__(self, model):
        super().__init__()
        encoder = model.encoder
        config = encoder.config
        self.subsampling = encoder.subsampling
        self.encode_positions = encoder.encode_positions
        self.layers = encoder.layers
        self.encoder_projector = model.encoder_projector
        self.input_scale = encoder.input_scale
        self.left_context = config.sliding_window - 1
        self.chunk_size = NUM_LOOKAHEAD_TOKENS + 1
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.subsampling_convs = [self.subsampling.conv_in] + [
            layer.depthwise_conv for layer in self.subsampling.layers
        ]

    def state_shapes(self, features_shape):
        """Return the shape of each state tensor, found from one dry run."""
        shapes = []
        hidden = torch.zeros(features_shape).unsqueeze(1)
        for index, conv in enumerate(self.subsampling_convs):
            hidden = nn.functional.pad(hidden, (conv.freq_pad[0], conv.freq_pad[1]))
            shapes.append((f"subsampling_{index}", [1, hidden.shape[1], conv.left_pad, hidden.shape[3]], "float32"))
            hidden = torch.zeros(1, conv.out_channels, 1, (hidden.shape[3] - conv.kernel_size[1]) // conv.stride[1] + 1)
        num_layers = len(self.layers)
        hidden_size = self.layers[0].self_attn.q_proj.in_features
        conv_left_pad = self.layers[0].conv.depthwise_conv.left_pad
        shapes.append(("attention_keys", [num_layers, 1, self.left_context, hidden_size], "float32"))
        shapes.append(("attention_values", [num_layers, 1, self.left_context, hidden_size], "float32"))
        shapes.append(("depthwise_conv", [num_layers, 1, hidden_size, conv_left_pad], "float32"))
        shapes.append(("cached_frames", [1], "int64"))
        return shapes

    def subsample(self, features, subsampling_states):
        hidden = features.unsqueeze(1)
        next_states = []
        convs = self.subsampling_convs
        for index, conv in enumerate(convs):
            hidden = nn.functional.pad(hidden, (conv.freq_pad[0], conv.freq_pad[1]))
            cache = subsampling_states[index]
            frames = hidden.shape[2]
            padded = torch.cat([torch.zeros_like(cache[:, :, :1]), cache, hidden], dim=2)
            padded = padded[:, :, 1 - frames % 2 :]
            next_states.append(torch.cat([cache, hidden], dim=2)[:, :, -conv.left_pad :])
            hidden = nn.Conv2d.forward(conv, padded)
            if index > 0:
                hidden = self.subsampling.layers[index - 1].pointwise_conv(hidden)
            hidden = self.subsampling.act_fn(hidden)
        hidden = hidden.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[2], -1)
        return self.subsampling.linear(hidden), next_states

    def attention_mask(self, frames, cached_frames):
        query = torch.arange(frames) + self.left_context
        key = torch.arange(self.left_context + frames)
        chunk_distance = query[:, None] // self.chunk_size - key[None, :] // self.chunk_size
        in_window = (chunk_distance >= 0) & (chunk_distance <= self.left_context // self.chunk_size)
        filled = key[None, :] >= self.left_context - cached_frames
        return in_window & filled

    def attend(self, attention, hidden, position_embeddings, keys_cache, values_cache, mask):
        batch, frames, _ = hidden.shape
        all_keys = torch.cat([keys_cache, attention.k_proj(hidden)], dim=1)
        all_values = torch.cat([values_cache, attention.v_proj(hidden)], dim=1)
        total = all_keys.shape[1]
        query = attention.q_proj(hidden).view(batch, frames, self.num_heads, self.head_dim).transpose(1, 2)
        keys = all_keys.view(batch, total, self.num_heads, self.head_dim).transpose(1, 2)
        values = all_values.view(batch, total, self.num_heads, self.head_dim).transpose(1, 2)
        query_u = query + attention.bias_u.view(1, self.num_heads, 1, self.head_dim)
        query_v = query + attention.bias_v.view(1, self.num_heads, 1, self.head_dim)
        relative_keys = attention.relative_k_proj(position_embeddings)
        relative_keys = relative_keys.view(batch, -1, self.num_heads, self.head_dim)
        position_scores = attention._rel_shift(query_v @ relative_keys.permute(0, 2, 3, 1))[..., :total]
        scores = (query_u @ keys.transpose(2, 3) + position_scores) * attention.scaling
        scores = scores.masked_fill(mask.logical_not(), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        output = (weights @ values).transpose(1, 2).reshape(batch, frames, -1)
        return attention.o_proj(output), all_keys[:, -self.left_context :], all_values[:, -self.left_context :]

    def convolve(self, module, hidden, cache):
        hidden = nn.functional.glu(module.pointwise_conv1(hidden.transpose(1, 2)), dim=1)
        padded = torch.cat([cache, hidden], dim=2)
        next_cache = padded[:, :, -module.depthwise_conv.left_pad :]
        hidden = nn.Conv1d.forward(module.depthwise_conv, padded)
        hidden = module.norm(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = module.pointwise_conv2(module.activation(hidden))
        return hidden.transpose(1, 2), next_cache

    def forward(
        self,
        features,
        subsampling_0,
        subsampling_1,
        subsampling_2,
        attention_keys,
        attention_values,
        depthwise_conv,
        cached_frames,
    ):
        hidden, next_subsampling = self.subsample(features, [subsampling_0, subsampling_1, subsampling_2])
        hidden = hidden * self.input_scale
        frames = hidden.shape[1]
        mask = self.attention_mask(frames, cached_frames)
        position_embeddings = self.encode_positions(hidden, cached_frames=self.left_context)
        next_keys, next_values, next_conv = [], [], []
        for index, layer in enumerate(self.layers):
            residual = hidden
            hidden = residual + 0.5 * layer.feed_forward1(layer.norm_feed_forward1(hidden))
            attended, keys, values = self.attend(
                layer.self_attn,
                layer.norm_self_att(hidden),
                position_embeddings,
                attention_keys[index],
                attention_values[index],
                mask,
            )
            hidden = hidden + attended
            convolved, conv_cache = self.convolve(layer.conv, layer.norm_conv(hidden), depthwise_conv[index])
            hidden = hidden + convolved
            hidden = hidden + 0.5 * layer.feed_forward2(layer.norm_feed_forward2(hidden))
            hidden = layer.norm_out(hidden)
            next_keys.append(keys)
            next_values.append(values)
            next_conv.append(conv_cache)
        next_cached_frames = torch.clamp(cached_frames + frames, max=self.left_context)
        return (
            self.encoder_projector(hidden),
            *next_subsampling,
            torch.stack(next_keys),
            torch.stack(next_values),
            torch.stack(next_conv),
            next_cached_frames,
        )


class DecoderStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.decoder

    def forward(self, token, state_h, state_c):
        embedded = self.decoder.embedding(token[:, None])
        output, (next_h, next_c) = self.decoder.lstm(embedded, (state_h, state_c))
        return self.decoder.decoder_projector(output[:, 0]), next_h, next_c


class JointStep(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.joint = model.joint

    def forward(self, encoded, prediction):
        logits = self.joint.head(self.joint.activation(encoded + prediction))
        return torch.log_softmax(logits, dim=-1)


def export(module, arguments, path, input_names, output_names, dynamic_shapes):
    """Write one graph. A graph over 2 GB keeps its weights in `<file>.data`."""
    program = torch.onnx.export(
        module,
        arguments,
        dynamo=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_shapes=dynamic_shapes,
        opset_version=OPSET,
        optimize=True,
    )
    program.save(str(path))


def streaming_feature_chunks(processor, audio):
    """Return the mel chunks that the Transformers streaming example feeds to `generate`."""
    sample_rate = processor.feature_extractor.sampling_rate
    hop_length = processor.feature_extractor.hop_length
    n_fft = processor.feature_extractor.n_fft
    first_inputs = processor(
        audio[: processor.num_samples_first_audio_chunk],
        sampling_rate=sample_rate,
        is_streaming=True,
        is_first_audio_chunk=True,
        return_tensors="pt",
    )
    chunks = [first_inputs.input_features[:, : processor.num_mel_frames_first_audio_chunk, :].float()]
    mel_frame = processor.num_mel_frames_first_audio_chunk
    start = mel_frame * hop_length - n_fft // 2
    while (end := start + processor.num_samples_per_audio_chunk) < audio.shape[0]:
        inputs = processor(
            audio[start:end],
            sampling_rate=sample_rate,
            is_streaming=True,
            is_first_audio_chunk=False,
            return_tensors="pt",
        )
        chunks.append(inputs.input_features.float())
        mel_frame += processor.num_mel_frames_per_audio_chunk
        start = mel_frame * hop_length - n_fft // 2
    return chunks


def reference_encoder_outputs(model, chunks):
    """Run the Transformers streaming encoder chunk by chunk, as `generate` does."""
    outputs = []
    cache = padding_cache = None
    for chunk in chunks:
        result = model.get_audio_features(
            input_features=chunk,
            cache=cache,
            padding_cache=padding_cache,
            num_lookahead_tokens=NUM_LOOKAHEAD_TOKENS,
            use_cache=True,
            output_attention_mask=False,
        )
        cache, padding_cache = result.cache, result.padding_cache
        outputs.append(result.pooler_output)
    return outputs


def greedy(encoded_frames, run_decoder, run_joint, blank_id, max_symbols, hidden, layers):
    tokens = []
    state_h = np.zeros((layers, 1, hidden), np.float32)
    state_c = np.zeros((layers, 1, hidden), np.float32)
    prediction, state_h, state_c = run_decoder(np.array([blank_id], np.int64), state_h, state_c)
    for frame in encoded_frames:
        for _ in range(max_symbols):
            token = int(np.argmax(run_joint(frame[None, :], prediction)[0]))
            if token == blank_id:
                break
            tokens.append(token)
            prediction, state_h, state_c = run_decoder(np.array([token], np.int64), state_h, state_c)
    return tokens


def main(output_directory):
    output_directory.mkdir(parents=True, exist_ok=True)
    parity_directory = output_directory / "parity"
    parity_directory.mkdir(exist_ok=True)

    snapshot = Path(snapshot_download(MODEL_ID, allow_patterns=["*.json", "model.safetensors"]))
    revision = snapshot.name
    processor = AutoProcessor.from_pretrained(snapshot)
    processor.set_num_lookahead_tokens(NUM_LOOKAHEAD_TOKENS)
    model = AutoModelForRNNT.from_pretrained(snapshot, dtype=torch.float32).eval()
    config = model.config
    extractor = processor.feature_extractor
    first_frames = processor.num_mel_frames_first_audio_chunk
    chunk_frames = processor.num_mel_frames_per_audio_chunk

    sample_rate = extractor.sampling_rate
    audio = load_audio(PARITY_AUDIO_URL, sampling_rate=sample_rate)[: PARITY_AUDIO_SECONDS * sample_rate]
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    features = processor(audio, sampling_rate=sample_rate, return_tensors="pt").input_features.float()

    encoder_step = StreamingEncoderStep(model).eval()
    state_specs = encoder_step.state_shapes((1, chunk_frames, extractor.feature_size))
    zero_states = [torch.zeros(shape, dtype=getattr(torch, dtype)) for _, shape, dtype in state_specs]

    with torch.no_grad():
        chunks = streaming_feature_chunks(processor, audio)
        streamed = torch.cat(chunks, dim=1)
        offline_difference = (streamed - features[:, : streamed.shape[1]]).abs().max().item()
        print(f"streamed vs whole-clip features: max abs diff {offline_difference:.2e}")
        reference_outputs = reference_encoder_outputs(model, chunks)
        states = zero_states
        worst = 0.0
        for chunk, expected in zip(chunks, reference_outputs):
            encoded, *states = encoder_step(chunk, *states)
            worst = max(worst, (encoded - expected).abs().max().item())
        print(f"functional encoder vs Transformers: max abs diff {worst:.2e} over {len(chunks)} chunks")
        if worst > 1e-3:
            sys.exit("the functional encoder does not match the Transformers encoder")

        state_names = [name for name, _, _ in state_specs]
        frames = torch.export.Dim("frames", min=first_frames, max=4 * chunk_frames)
        export(
            encoder_step,
            (chunks[1], *zero_states),
            output_directory / "encoder.onnx",
            ["features", *state_names],
            ["encoded", *[f"next_{name}" for name in state_names]],
            ({1: frames}, *[None] * len(state_names)),
        )

        hidden = config.decoder_hidden_size
        layers = config.num_decoder_layers
        batch = torch.export.Dim("batch", min=1, max=64)
        export(
            DecoderStep(model).eval(),
            (torch.tensor([config.blank_token_id, 5]), torch.zeros(layers, 2, hidden), torch.zeros(layers, 2, hidden)),
            output_directory / "decoder.onnx",
            ["token", "state_h", "state_c"],
            ["prediction", "next_state_h", "next_state_c"],
            ({0: batch}, {1: batch}, {1: batch}),
        )
        export(
            JointStep(model).eval(),
            (torch.zeros(2, hidden), torch.zeros(2, hidden)),
            output_directory / "joint.onnx",
            ["encoded", "prediction"],
            ["log_probs"],
            ({0: batch}, {0: batch}),
        )

    write_variants(output_directory)
    write_vocab(output_directory / "vocab.txt", processor.tokenizer, config)

    encoder_config = {
        "file": "encoder.onnx",
        "features_input": "features",
        "encoded_output": "encoded",
        "states": [
            {"input": name, "output": f"next_{name}", "shape": shape, "dtype": dtype}
            for name, shape, dtype in state_specs
        ],
    }
    (output_directory / "config.json").write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "revision": revision,
                "sample_rate": sample_rate,
                "n_fft": extractor.n_fft,
                "win_length": extractor.win_length,
                "hop_length": extractor.hop_length,
                "n_mels": extractor.feature_size,
                "preemphasis": extractor.preemphasis,
                "log_guard": 2.0**-24,
                "num_lookahead_tokens": NUM_LOOKAHEAD_TOKENS,
                "subsampling_factor": config.encoder_config.subsampling_factor,
                "first_chunk_mel_frames": first_frames,
                "chunk_mel_frames": chunk_frames,
                "blank_id": config.blank_token_id,
                "vocab_size": config.vocab_size,
                "max_symbols_per_step": config.max_symbols_per_step,
                "joint_hidden": hidden,
                "encoder": encoder_config,
                "decoder": {"file": "decoder.onnx", "layers": layers, "hidden": hidden},
                "joint": {"file": "joint.onnx"},
            },
            indent=2,
        )
        + "\n"
    )

    write_parity(
        parity_directory, model, processor, audio, features, chunks, state_specs, output_directory, config
    )


def write_variants(output_directory):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.transformers.float16 import convert_float_to_float16

    for name in ("encoder", "decoder", "joint"):
        source = output_directory / f"{name}.onnx"
        quantize_dynamic(source, output_directory / f"{name}.int8.onnx", weight_type=QuantType.QInt8)
        half = convert_float_to_float16(
            onnx.load(source),
            keep_io_types=True,
            op_block_list=["Softmax", "LayerNormalization", "LSTM"],
            disable_shape_infer=True,
        )
        onnx.save(half, output_directory / f"{name}.fp16.onnx")


def write_vocab(path, tokenizer, config):
    lines = []
    for token_id in range(config.vocab_size):
        piece = "<blank>" if token_id == config.blank_token_id else tokenizer.convert_ids_to_tokens(token_id)
        lines.append(f"{piece} {token_id}")
    path.write_text("\n".join(lines) + "\n")


def onnx_session(path):
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def run_onnx_stream(output_directory, suffix, chunks, state_specs, config):
    encoder = onnx_session(output_directory / f"encoder{suffix}.onnx")
    decoder = onnx_session(output_directory / f"decoder{suffix}.onnx")
    joint = onnx_session(output_directory / f"joint{suffix}.onnx")
    states = {name: np.zeros(shape, np.dtype(dtype)) for name, shape, dtype in state_specs}
    encoded_frames = []
    timings = []
    for chunk in chunks:
        started = time.perf_counter()
        outputs = encoder.run(None, {"features": chunk.numpy(), **states})
        timings.append(time.perf_counter() - started)
        encoded_frames.extend(outputs[0][0])
        states = {name: value for (name, _, _), value in zip(state_specs, outputs[1:])}

    def run_decoder(token, state_h, state_c):
        return decoder.run(None, {"token": token, "state_h": state_h, "state_c": state_c})

    def run_joint(encoded, prediction):
        return joint.run(None, {"encoded": encoded, "prediction": prediction})[0]

    tokens = greedy(
        encoded_frames,
        run_decoder,
        run_joint,
        config.blank_token_id,
        config.max_symbols_per_step,
        config.decoder_hidden_size,
        config.num_decoder_layers,
    )
    later_chunks = sorted(timings[1:])
    return tokens, later_chunks[len(later_chunks) // 2]


def reference_transcript(model, processor, chunks):
    with torch.no_grad():
        output = model.generate(
            input_features=(chunk for chunk in chunks),
            num_lookahead_tokens=NUM_LOOKAHEAD_TOKENS,
            return_dict_in_generate=True,
        )
    return processor.decode(output.sequences[0], skip_special_tokens=True)


def write_parity(parity_directory, model, processor, audio, features, chunks, state_specs, output_directory, config):
    audio.astype("<f4").tofile(parity_directory / "audio.f32")
    features[0].numpy().astype("<f4").tofile(parity_directory / "features.f32")
    (parity_directory / "features.json").write_text(
        json.dumps({"frames": int(features.shape[1]), "mels": int(features.shape[2])}) + "\n"
    )
    reference = reference_transcript(model, processor, chunks).strip()
    (parity_directory / "reference.txt").write_text(reference + "\n")

    results = {}
    for suffix in ("", ".int8", ".fp16"):
        tokens, chunk_seconds = run_onnx_stream(output_directory, suffix, chunks, state_specs, config)
        text = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        results[suffix or ".fp32"] = (text, chunk_seconds)
        print(f"{suffix or '.fp32'}: median later-chunk encoder time {chunk_seconds * 1000:.1f} ms")
        print(f"  {text}")
    onnx_greedy = results[".fp32"][0]
    (parity_directory / "onnx_greedy.txt").write_text(onnx_greedy + "\n")
    print(f"reference: {reference}")
    if onnx_greedy != reference:
        sys.exit("the ONNX greedy transcript does not match the Transformers transcript")
    print("parity: the ONNX greedy transcript matches the Transformers transcript")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: export_nemotron.py OUTPUT_DIRECTORY")
    main(Path(sys.argv[1]).expanduser())
