package text

import l "../../wotan/wotan/linalg"
import nn "../../wotan/wotan/nn"
import t "../../wotan/wotan/tensor"
import "core:math"
import "core:math/rand"

// Grapheme-to-phoneme model: a transformer encoder-decoder (Vaswani et al.
// 2017) over letters and stressed ARPAbet phonemes, for words that are not
// in the pronouncing dictionary.

// Input letters: id 0 is padding, 1 unknown, then these characters.
G2P_GRAPHEMES :: "'-.abcdefghijklmnopqrstuvwxyz"
G2P_SRC_PAD :: 0
G2P_SRC_UNK :: 1
G2P_SRC_VOCAB :: 2 + len(G2P_GRAPHEMES)

// Output symbols: padding, begin and end of sequence, then the 69 ARPAbet
// ids shifted by G2P_TGT_PHONE_BASE.
G2P_TGT_PAD :: 0
G2P_TGT_BOS :: 1
G2P_TGT_EOS :: 2
G2P_TGT_PHONE_BASE :: 3
G2P_TGT_VOCAB :: G2P_TGT_PHONE_BASE + ARPABET_COUNT

// Longest word and pronunciation the model reads or writes (CMUdict's
// longest have 28 letters and 28 phonemes).
G2P_MAX_LEN :: 40

G2P_Config :: struct {
	d_model:    int,
	heads:      int,
	d_ff:       int,
	enc_layers: int,
	dec_layers: int,
	dropout:    f64,
}

// 3 + 3 layers of width 256: about 5.5 million parameters, the size of the
// transformer G2P models published for CMUdict.
G2P_DEFAULT :: G2P_Config {
	d_model    = 256,
	heads      = 4,
	d_ff       = 1024,
	enc_layers = 3,
	dec_layers = 3,
	dropout    = 0.1,
}

G2P_Encoder_Block :: struct {
	attn:     nn.MultiHeadAttentionLayer,
	ffn:      nn.FFNLayer,
	ln1, ln2: nn.LayerNormLayer,
}

G2P_Decoder_Block :: struct {
	self_attn:     nn.MultiHeadAttentionLayer, // causal
	cross:         nn.CrossAttentionLayer,
	ffn:           nn.FFNLayer,
	ln1, ln2, ln3: nn.LayerNormLayer,
}

// Post-LayerNorm blocks as wotan's and PyTorch's transformer layers, with
// key-padding masks in the encoder and the cross-attention, and dropout on
// the embeddings and on every sub-layer output.
G2P_Model :: struct {
	cfg:     G2P_Config,
	src_emb: nn.EmbeddingLayer,
	tgt_emb: nn.EmbeddingLayer,
	pe:      nn.PositionalEncoding,
	enc:     []G2P_Encoder_Block,
	dec:     []G2P_Decoder_Block,
	out:     nn.LinearLayer,
}

// A new model with random weights from core:math/rand (seed it with rand.reset).
g2p_model_new :: proc(cfg := G2P_DEFAULT) -> G2P_Model {
	m := G2P_Model {
		cfg     = cfg,
		src_emb = nn.embedding_layer_new(G2P_SRC_VOCAB, cfg.d_model),
		tgt_emb = nn.embedding_layer_new(G2P_TGT_VOCAB, cfg.d_model),
		pe      = nn.positional_encoding_new(G2P_MAX_LEN + 2, cfg.d_model),
		enc     = make([]G2P_Encoder_Block, cfg.enc_layers),
		dec     = make([]G2P_Decoder_Block, cfg.dec_layers),
	}
	for &b in m.enc {
		b.attn = nn.multi_head_attention_layer_new(cfg.d_model, cfg.heads)
		b.ffn = nn.ffn_layer_new(cfg.d_model, cfg.d_ff)
		b.ln1 = nn.layer_norm_layer_new(cfg.d_model)
		b.ln2 = nn.layer_norm_layer_new(cfg.d_model)
	}
	for &b in m.dec {
		b.self_attn = nn.multi_head_attention_layer_new(cfg.d_model, cfg.heads, is_causal = true)
		b.cross = nn.cross_attention_layer_new(cfg.d_model, cfg.heads)
		b.ffn = nn.ffn_layer_new(cfg.d_model, cfg.d_ff)
		b.ln1 = nn.layer_norm_layer_new(cfg.d_model)
		b.ln2 = nn.layer_norm_layer_new(cfg.d_model)
		b.ln3 = nn.layer_norm_layer_new(cfg.d_model)
	}
	m.out = nn.linear_layer_new(cfg.d_model, G2P_TGT_VOCAB)
	return m
}

g2p_model_free :: proc(m: ^G2P_Model) {
	nn.embedding_layer_free(&m.src_emb)
	nn.embedding_layer_free(&m.tgt_emb)
	nn.positional_encoding_free(&m.pe)
	for &b in m.enc {
		nn.multi_head_attention_layer_free(&b.attn)
		nn.ffn_layer_free(&b.ffn)
		nn.layer_norm_layer_free(&b.ln1)
		nn.layer_norm_layer_free(&b.ln2)
	}
	for &b in m.dec {
		nn.multi_head_attention_layer_free(&b.self_attn)
		nn.cross_attention_layer_free(&b.cross)
		nn.ffn_layer_free(&b.ffn)
		nn.layer_norm_layer_free(&b.ln1)
		nn.layer_norm_layer_free(&b.ln2)
		nn.layer_norm_layer_free(&b.ln3)
	}
	delete(m.enc)
	delete(m.dec)
	nn.linear_layer_free(&m.out)
	m^ = {}
}

// Every parameter tensor in a fixed order (for the optimizer, moving to the
// GPU, and checkpoints).
g2p_parameters :: proc(m: ^G2P_Model, allocator := context.allocator) -> [dynamic]^t.Tensor {
	ps := make([dynamic]^t.Tensor, allocator)
	lin :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.LinearLayer) {append(ps, x.weights, x.bias)}
	norm :: proc(ps: ^[dynamic]^t.Tensor, x: ^nn.LayerNormLayer) {append(ps, x.gamma, x.beta)}
	append(&ps, m.src_emb.weight, m.tgt_emb.weight)
	for &b in m.enc {
		lin(&ps, &b.attn.q_proj)
		lin(&ps, &b.attn.k_proj)
		lin(&ps, &b.attn.v_proj)
		lin(&ps, &b.attn.out_proj)
		lin(&ps, &b.ffn.fc1)
		lin(&ps, &b.ffn.fc2)
		norm(&ps, &b.ln1)
		norm(&ps, &b.ln2)
	}
	for &b in m.dec {
		lin(&ps, &b.self_attn.q_proj)
		lin(&ps, &b.self_attn.k_proj)
		lin(&ps, &b.self_attn.v_proj)
		lin(&ps, &b.self_attn.out_proj)
		lin(&ps, &b.cross.q_proj)
		lin(&ps, &b.cross.k_proj)
		lin(&ps, &b.cross.v_proj)
		lin(&ps, &b.cross.out_proj)
		lin(&ps, &b.ffn.fc1)
		lin(&ps, &b.ffn.fc2)
		norm(&ps, &b.ln1)
		norm(&ps, &b.ln2)
		norm(&ps, &b.ln3)
	}
	lin(&ps, &m.out)
	return ps
}

g2p_parameter_count :: proc(m: ^G2P_Model) -> int {
	ps := g2p_parameters(m, context.temp_allocator)
	defer delete(ps)
	n := 0
	for p in ps {
		n += t.tensor_numel(p)
	}
	return n
}

// Letter ids of a word (lowercased; characters outside G2P_GRAPHEMES are unknown).
g2p_encode_word :: proc(word: string, out: []f64) -> int {
	n := min(len(word), len(out))
	for i in 0 ..< n {
		c := word[i]
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		id := G2P_SRC_UNK
		for g, k in transmute([]u8)string(G2P_GRAPHEMES) {
			if g == c {
				id = 2 + k
				break
			}
		}
		out[i] = f64(id)
	}
	return n
}

// The tensors of one batch: letters and their padding mask, the decoder input
// (begin symbol then the phonemes, padded), and the flat positions and ids
// of the real target symbols (phonemes then the end symbol).
G2P_Batch :: struct {
	batch, src_len, tgt_len: int,
	src:                     ^t.Tensor, // [B, S_src] ids
	src_mask:                ^t.Tensor, // [B, S_src] 1 real / 0 padding
	tgt_in:                  ^t.Tensor, // [B, S_tgt] ids
	tgt_mask:                ^t.Tensor, // [B, S_tgt]
	positions:               []int, // b * S_tgt + j of each real target
	targets:                 []int,
}

// Builds a batch from words and pronunciations (ARPAbet ids). Pronunciations
// may be nil (inference: only the encoder part is filled).
g2p_batch_make :: proc(words: []string, prons: [][]u8) -> G2P_Batch {
	B := len(words)
	src_len, tgt_len := 1, 1
	for w in words {
		src_len = max(src_len, min(len(w), G2P_MAX_LEN))
	}
	for p in prons {
		tgt_len = max(tgt_len, min(len(p), G2P_MAX_LEN) + 1)
	}
	b := G2P_Batch {
		batch   = B,
		src_len = src_len,
		tgt_len = tgt_len,
	}
	b.src = ids_tensor(B, src_len)
	b.src_mask = ids_tensor(B, src_len)
	for w, i in words {
		n := g2p_encode_word(w, b.src.data.data[i * src_len:(i + 1) * src_len])
		for j in 0 ..< n {
			b.src_mask.data.data[i * src_len + j] = 1
		}
	}
	if prons == nil {
		return b
	}
	b.tgt_in = ids_tensor(B, tgt_len)
	b.tgt_mask = ids_tensor(B, tgt_len)
	positions := make([dynamic]int)
	targets := make([dynamic]int)
	for p, i in prons {
		n := min(len(p), G2P_MAX_LEN)
		row := b.tgt_in.data.data[i * tgt_len:(i + 1) * tgt_len]
		mask := b.tgt_mask.data.data[i * tgt_len:(i + 1) * tgt_len]
		row[0] = G2P_TGT_BOS
		for j in 0 ..= n {
			mask[j] = 1
			if j < n {
				row[j + 1] = f64(G2P_TGT_PHONE_BASE + int(p[j]))
			}
			append(&positions, i * tgt_len + j)
			append(&targets, j < n ? G2P_TGT_PHONE_BASE + int(p[j]) : G2P_TGT_EOS)
		}
	}
	b.positions = positions[:]
	b.targets = targets[:]
	return b
}

g2p_batch_free :: proc(b: ^G2P_Batch) {
	for x in ([4]^t.Tensor{b.src, b.src_mask, b.tgt_in, b.tgt_mask}) {
		if x != nil {
			t.tensor_free(x)
		}
	}
	delete(b.positions)
	delete(b.targets)
	b^ = {}
}

@(private)
ids_tensor :: proc(B, S: int) -> ^t.Tensor {
	x := t.tensor_new(l.matrix_new(f64, 1, B * S))
	x.shape = {B, S, 1, 1}
	return x
}

// Encoder: letters [B, S_src] -> memory [B, S_src, d_model].
g2p_encode :: proc(m: ^G2P_Model, src, src_mask: ^t.Tensor, training: bool) -> ^t.Tensor {
	p := m.cfg.dropout
	x := embed(m, &m.src_emb, src, training)
	for &b in m.enc {
		a := nn.multi_head_attention_layer_forward(&b.attn, x, src_mask)
		x = nn.layer_norm_layer_forward(&b.ln1, t.tensor_add(x, t.tensor_dropout(a, p, training)))
		f := nn.ffn_layer_forward(&b.ffn, x)
		x = nn.layer_norm_layer_forward(&b.ln2, t.tensor_add(x, t.tensor_dropout(f, p, training)))
	}
	return x
}

// Decoder: memory and decoder input [B, S_tgt] -> logits [B, S_tgt, G2P_TGT_VOCAB].
g2p_decode :: proc(m: ^G2P_Model, memory: ^t.Tensor, src_pad: []f64, tgt_in, tgt_mask: ^t.Tensor, training: bool) -> ^t.Tensor {
	p := m.cfg.dropout
	B, S_tgt, S_src := tgt_in.shape[0], tgt_in.shape[1], memory.shape[1]
	y := embed(m, &m.tgt_emb, tgt_in, training)
	for &b in m.dec {
		a := nn.multi_head_attention_layer_forward(&b.self_attn, y, tgt_mask)
		y = nn.layer_norm_layer_forward(&b.ln1, t.tensor_add(y, t.tensor_dropout(a, p, training)))
		// cross-attention with the letters' padding hidden
		c := &b.cross
		q := nn.linear_forward(&c.q_proj, y)
		k := nn.linear_forward(&c.k_proj, memory)
		v := nn.linear_forward(&c.v_proj, memory)
		att := t.tensor_multi_head_attention(q, k, v, B, S_tgt, S_src, c.num_heads, c.head_dim, key_padding = src_pad)
		x := nn.linear_forward(&c.out_proj, att)
		y = nn.layer_norm_layer_forward(&b.ln2, t.tensor_add(y, t.tensor_dropout(x, p, training)))
		f := nn.ffn_layer_forward(&b.ffn, y)
		y = nn.layer_norm_layer_forward(&b.ln3, t.tensor_add(y, t.tensor_dropout(f, p, training)))
	}
	return nn.linear_forward(&m.out, y)
}

@(private)
embed :: proc(m: ^G2P_Model, emb: ^nn.EmbeddingLayer, ids: ^t.Tensor, training: bool) -> ^t.Tensor {
	x := nn.embedding_layer_forward(emb, ids)
	x = t.tensor_scale(x, math.sqrt(f64(m.cfg.d_model)))
	x = nn.positional_encoding_forward(&m.pe, x)
	return t.tensor_dropout(x, m.cfg.dropout, training)
}

// Mean cross-entropy over the real target symbols of a batch (padding is
// left out by gathering only the real positions).
g2p_loss :: proc(m: ^G2P_Model, b: ^G2P_Batch, training: bool) -> ^t.Tensor {
	memory := g2p_encode(m, b.src, b.src_mask, training)
	logits := g2p_decode(m, memory, b.src_mask.data.data, b.tgt_in, b.tgt_mask, training)
	flat := t.tensor_reshape(logits, {1, b.batch * b.tgt_len, G2P_TGT_VOCAB, 1})
	real := t.tensor_index_select_time(flat, b.positions)
	return t.tensor_cross_entropy_loss(real, b.targets)
}

// Greedy decoding of a batch of words: per word the ARPAbet ids up to the end
// symbol (at most G2P_MAX_LEN), allocated with `allocator`. Runs in its own
// no-grad graph scope; works with the model on the CPU or the GPU.
g2p_predict :: proc(m: ^G2P_Model, words: []string, allocator := context.allocator) -> [][]u8 {
	B := len(words)
	out := make([][]u8, B, allocator)
	if B == 0 {
		return out
	}
	b := g2p_batch_make(words, nil)
	defer g2p_batch_free(&b)
	prefix := make([dynamic]u8, context.temp_allocator)
	defer delete(prefix)
	seqs := make([][dynamic]u8, B, context.temp_allocator)
	defer {
		for s in seqs {
			delete(s)
		}
		delete(seqs, context.temp_allocator)
	}
	done := make([]bool, B, context.temp_allocator)
	defer delete(done, context.temp_allocator)
	for i in 0 ..< B {
		seqs[i] = make([dynamic]u8, context.temp_allocator)
	}

	// the encoder output is computed once (outside a scope, so its detached
	// copy outlives the pass) and each decoding step runs in its own no-grad
	// scope, which frees that step's tensors
	encoded := g2p_encode(m, b.src, b.src_mask, false)
	memory := t.tensor_detach(encoded)
	t.tensor_free_graph(encoded)
	defer t.tensor_free(memory)
	scope: t.Graph_Scope
	defer t.graph_scope_destroy(&scope)
	for step in 1 ..= G2P_MAX_LEN + 1 {
		tgt := ids_tensor(B, step)
		mask := ids_tensor(B, step)
		defer {
			t.tensor_free(tgt)
			t.tensor_free(mask)
		}
		t.graph_begin(&scope, no_grad = true)
		defer t.graph_end(&scope)
		for i in 0 ..< B {
			row := tgt.data.data[i * step:(i + 1) * step]
			row[0] = G2P_TGT_BOS
			for j in 1 ..< step {
				row[j] = j - 1 < len(seqs[i]) ? f64(G2P_TGT_PHONE_BASE + int(seqs[i][j - 1])) : G2P_TGT_EOS
			}
			for j in 0 ..< step {
				mask.data.data[i * step + j] = 1
			}
		}
		logits := g2p_decode(m, memory, b.src_mask.data.data, tgt, mask, false)
		vals := t.tensor_values(logits)
		all_done := true
		for i in 0 ..< B {
			if done[i] {
				continue
			}
			row := vals[(i * step + step - 1) * G2P_TGT_VOCAB:(i * step + step) * G2P_TGT_VOCAB]
			best := G2P_TGT_EOS
			for k in G2P_TGT_PHONE_BASE ..< G2P_TGT_VOCAB {
				if row[k] > row[best] {
					best = k
				}
			}
			if best == G2P_TGT_EOS || len(seqs[i]) >= G2P_MAX_LEN {
				done[i] = true
			} else {
				append(&seqs[i], u8(best - G2P_TGT_PHONE_BASE))
				all_done = false
			}
		}
		if all_done {
			break
		}
	}
	for i in 0 ..< B {
		out[i] = make([]u8, len(seqs[i]), allocator)
		copy(out[i], seqs[i][:])
	}
	return out
}

@(private = "file")
_ :: rand.reset
