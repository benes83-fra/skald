package common

import acoustic "../../skald/acoustic"
import text "../../skald/text"
import vocoder "../../skald/vocoder"
import "core:os"
import "core:path/filepath"

// A small dictionary covering the test sentences.
INFER_DICT :: `hello HH AH0 L OW1
world W ER1 L D
this DH IH1 S
is IH1 Z
a AH0
test T EH1 S T
again AH0 G EH1 N
`

// The files of a tiny voice in `dir`: the multi-speaker parity acoustic model
// (speaker_dim 3), a tiny vocoder of the same mel bands, the parity G2P model
// and INFER_DICT. With `adapted` the acoustic model has a voice of its own.
Tiny_Voice_Files :: struct {
	acoustic, vocoder, g2p, lexicon: string,
}

tiny_voice_files :: proc(dir: string, adapted := false) -> (f: Tiny_Voice_Files, ok: bool) {
	join :: proc(dir, name: string) -> string {return filepath.join({dir, name}, context.temp_allocator) or_else ""}
	f = {join(dir, "acoustic.bin"), join(dir, "vocoder.bin"), join(dir, "g2p.bin"), join(dir, "cmudict.dict")}
	m := acoustic_parity_model(true)
	defer acoustic.acoustic_model_free(&m)
	if adapted {acoustic.acoustic_set_voice(&m, acoustic_parity_voice(context.temp_allocator))}
	g := vocoder.generator_new(VOCODER_TINY)
	defer vocoder.generator_free(&g)
	p := g2p_parity_model()
	defer text.g2p_model_free(&p)
	ok = acoustic.acoustic_save(&m, f.acoustic, nil, 7) && vocoder.generator_save(&g, f.vocoder, nil, 11) && text.g2p_save(&p, f.g2p, nil, 13)
	ok &&= os.write_entire_file(f.lexicon, transmute([]u8)string(INFER_DICT)) == nil
	return
}

TINY_SPEAKER := []f64{0.6, -0.48, 0.64}

