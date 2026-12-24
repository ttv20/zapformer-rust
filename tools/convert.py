"""convert.py MODEL.tzf OUT.zap: the file that the engine runs from, out of tinyasr's.

A .zap file is a .zfr file, which zipformer-rattle/tools/zfr.py describes, with other tensors. Each output of a matrix has
one scale here, and one for every 64 inputs there, so that the weights are rounded again, to 8 bits.

`config` has the version, and then of the model: stacks, frames to an output, frames of the past and in a chunk of a stream,
tokens that the decoder sees, those of its second convolution; and of each stack: channels, layers, how many frames
become one, heads, and the convolutions' length or 0.
"""
import pathlib, struct, sys, numpy as np
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'zipformer-rattle/tools'))
from zfr import matrix, save


def read(path):
    """The settings, the tensors in floats and the pieces of a .tzf file."""
    d, at = open(path, 'rb').read(), 4
    assert b'TZF3' <= d[:4] <= b'TZF7', 'not a .tzf file that this knows'

    def take(form):
        nonlocal at
        at += struct.calcsize('<' + form)
        return struct.unpack_from('<' + form, d, at - struct.calcsize('<' + form))[0]

    def text():
        return take(f'{take("H")}s').decode()

    def numbers(kind, n):
        nonlocal at
        at += -at % 4 + n * np.dtype(kind).itemsize
        return np.frombuffer(d, kind, n, at - n * np.dtype(kind).itemsize)

    settings = {text(): take('i') for _ in range(take('I'))}
    for _ in range(take('I')):
        name = text()
        settings[name] = text()
    tensors = {}
    for _ in range(take('I')):
        name, whole = text(), take('B')
        dims = [take('I') for _ in range(take('B'))]
        if not whole:
            tensors[name] = numbers('<f4', int(np.prod(dims))).reshape(dims)
            continue
        bits, group, half = take('B'), take('I'), take('B')
        line = -(-int(np.prod(dims[1:])) // group) * group
        codes = numbers('u1', dims[0] * line * bits // 8)
        codes = codes.view('i1') if bits == 8 else np.stack([codes & 15, codes >> 4], 1).ravel().astype('i1') - 8
        scales = numbers('<f2' if half else '<f4', dims[0] * line // group).astype('f4')
        real = codes.reshape(dims[0], -1, group) * scales.reshape(dims[0], -1, 1)
        tensors[name] = real.reshape(dims[0], -1)[:, :int(np.prod(dims[1:]))].reshape(dims)
    return settings, tensors, [text() for _ in range(take('I'))]


def convert(c, t, pieces):
    out, used = {}, set()

    def get(name):
        used.add(name)
        return t[name]

    def one(name):
        return float(get(name).item())

    def layer(to, w, bias=None, gain=1.0):
        """`w` has a row for each output. `gain` is for the whole weights, or for each output."""
        step = np.maximum(np.abs(w).max(1), 1e-30) / 127
        matrix(out, to, np.rint(w / step[:, None]).astype('i1').T, step * gain, bias)

    def linear(to, name, gain=1.0, out_gain=1.0):
        layer(to, get(name + '.weight').reshape(len(t[name + '.weight']), -1), get(name + '.bias') * out_gain, gain * out_gain)

    n = c['n_stacks']
    config = [1, n, c['output_downsampling_factor'], c['left_context'], c['chunk'], c['context'], c.get('dec_conv2_k', 0)]
    assert c['n_langs'] == 1 and c['shared'] + c['lang_size'] == len(pieces), 'only models of one language'

    # A patch has its frames first, then its bands, and then the channels. The activation here is a quarter of Zipformer's
    # at four times its input, so everything between the first convolution and the last matrix is four times as large.
    def patch(name):
        w = get(f'encoder_embed.conv.{name}.weight').transpose(2, 3, 1, 0)
        return w.reshape(-1, w.shape[3]), get(f'encoder_embed.conv.{name}.bias') * 4

    w, out['embed.first.bias'] = patch('0')
    out['embed.first'] = w * 4
    for to, name in ('embed.second', '3'), ('embed.third', '5'):
        w, bias = patch(name)
        layer(to, w.T, bias)
    depth = get('encoder_embed.convnext.depthwise_conv.weight')
    out['embed.depth'], out['embed.depth.bias'] = depth.reshape(len(depth), -1).T, get('encoder_embed.convnext.depthwise_conv.bias') * 4
    for to, name in ('embed.wide', 'pointwise_conv1'), ('embed.narrow', 'pointwise_conv2'):
        name = 'encoder_embed.convnext.' + name
        layer(to, get(name + '.weight').reshape(len(t[name + '.weight']), -1), get(name + '.bias') * 4)
    w = get('encoder_embed.out.weight').reshape(len(t['encoder_embed.out.weight']), len(depth), -1).transpose(0, 2, 1)
    layer('embed.out', w.reshape(len(w), -1), get('encoder_embed.out.bias') * 0.15 + get('lang_embed.weight')[0], 0.15 / 4)

    for s in range(n):
        dim, layers, factor, heads, kernel = stack = [c[f'{k}.{s}'] for k in ('encoder_dim', 'num_encoder_layers', 'downsampling_factor', 'num_heads', 'cnn_module_kernel')]
        assert [c[f'{k}.{s}'] for k in ('query_head_dim', 'value_head_dim', 'pos_head_dim')] == [48, 64, 4]
        config += stack
        name = f'encoder.encoders.{s}'
        proj = get(name + '.proj.weight')
        layer(f'{s}.in', proj)
        layer(f'{s}.out', proj.T)
        out[f'{s}.scales'] = np.concatenate([get(name + '.input_scale').ravel(), get(name + '.residual_scales')])
        for l in range(layers):
            a, b = f'{s}.{l}.', f'{name}.layers.{l}.'
            for i in (1, 2) if kernel else (1,):
                linear(f'{a}feed{i}.up', f'{b}feed_forward{i}.in_proj')
                linear(f'{a}feed{i}.down', f'{b}feed_forward{i}.out_proj')
            # The keys carry what divides the scores.
            gain = np.ones(heads * 100)
            gain[heads * 48:heads * 96] = 48 ** -0.5
            linear(a + 'ask', b + 'self_attn.qkp_in_proj', out_gain=gain)
            linear(a + 'values', b + 'self_attn.vg_in_proj')
            linear(a + 'mixed', b + 'self_attn.out_proj')
            out[a + 'places'] = get(b + 'self_attn.rel_pos.weight').reshape(heads * 4, 128)
            out[a + 'mean'] = get(b + 'self_attn.weighted_mean.weights').ravel()
            if kernel:
                linear(a + 'conv.up', b + 'conv_module.in_proj', 3.0)
                linear(a + 'conv.down', b + 'conv_module.out_proj')
                out[a + 'conv.weight'] = get(b + 'conv_module.depthwise_conv.weight').reshape(dim, kernel).T
                out[a + 'conv.mean'] = get(b + 'conv_module.weighted_mean.weights').ravel()
            # The gains and what they start from: of the attention's input, and of the layer's output.
            frames = 100 * abs(one(b + 'norm.ballast_frames'))
            out[a + 'norm'] = np.float32([one(b + 'self_attn.in_norm.scale'), max(one(b + 'self_attn.in_norm.eps') ** 2, 1e-12),
                                          one(b + 'norm.scale'), one(b + 'norm.offset'), frames, frames * one(b + 'norm.ballast_rms') ** 2])
    out['norm'] = np.float32([one('encoder.out_norm.scale'), max(one('encoder.out_norm.eps') ** 2, 1e-12)])

    # The decoder: a convolution over tokens in groups of four channels, maybe a gated one after it, and maybe an LSTM beside them.
    out['embedding'], out['decoder.conv'] = get('decoder.embedding.weight'), get('decoder.conv.weight')
    more = get('lang_dec.weight')[0] if 'lang_dec.weight' in t else 0
    layer('joiner.decoder', get('joiner.decoder_proj.weight'), get('joiner.decoder_proj.bias') + get('joiner.decoder_proj.weight') @ np.broadcast_to(more, 512))
    linear('joiner.encoder', 'joiner.encoder_proj')
    linear('joiner.tokens', 'joiner.output_linear')
    linear('joiner.lengths', 'joiner.duration_linear')
    if config[6]:
        out['decoder.deep'], out['decoder.deep.bias'] = get('decoder.conv2_dw.weight')[:, 0].T, get('decoder.conv2_dw.bias')
        linear('decoder.deep.up', 'decoder.conv2_in')
        layer('decoder.deep.down', get('decoder.conv2_out.weight'), None, one('decoder.conv2_gate.g'))
    if 'decoder.lstm.weight_ih_l0' in t:
        layer('decoder.lstm.token', get('decoder.lstm.weight_ih_l0'), get('decoder.lstm.bias_ih_l0') + get('decoder.lstm.bias_hh_l0'))
        layer('decoder.lstm.state', get('decoder.lstm.weight_hh_l0'))
        layer('decoder.lstm.down', get('decoder.lstm_proj.weight'), None, one('decoder.lstm_gate_m.g'))
    left = t.keys() - used
    assert not left, f'tensors that this engine has no use for: {sorted(left)[:9]}'
    out['config'] = np.int32(config)
    out['tokens'] = np.frombuffer(b''.join(p.encode() + b'\0' for p in pieces), 'u1')
    return {k: np.ascontiguousarray(v, 'f4') if v.dtype.kind == 'f' else v for k, v in out.items()}


if __name__ == '__main__':
    print(save(convert(*read(sys.argv[1])), sys.argv[2]), 'bytes')
