package main

import data "../skald/data"
import speaker "../skald/speaker"
import "core:fmt"
import "core:os"

// The S8 feature cache on real data: LibriTTS-R dev-clean prepared into a
// temporary folder (every utterance, its 40 speakers), and the encoder's
// features of the utterances of UTTERANCES (in audio_data_test.odin) against
// librosa, computed directly (1e-10 relative) and as stored (float32,
// 1e-6 relative).
speaker_cache_data_test :: proc() {
	fmt.println("speaker_cache_data_test: speaker feature cache of LibriTTS-R dev-clean; features against librosa")
	src, ok := data.libritts_r_dir("dev-clean", context.temp_allocator)
	if !ok {
		check(false, "LibriTTS-R dev-clean not found under the data root (set SKALD_DATA; see README, Data)")
		return
	}
	tmp, terr := os.make_directory_temp("", "skald_speaker_data_*", context.allocator)
	if terr != nil {
		check(false, "cannot create a temporary folder")
		return
	}
	defer {
		os.remove_all(tmp)
		delete(tmp)
	}
	r, rok := speaker.cache_build(src, tmp)
	check(rok, "cache_build failed")
	if !rok {return}
	check(r.utterances == 5736 && r.skipped == 0 && r.speakers == 40, "%d utterances of %d speakers, %d skipped (want 5736 of 40, none skipped)", r.utterances, r.speakers, r.skipped)
	c, cok := speaker.cache_open(tmp)
	check(cok, "cache_open failed")
	if !cok {return}
	defer speaker.cache_close(&c)
	refs := [3][]f64{REF_SPKMEL_0[:], REF_SPKMEL_1[:], REF_SPKMEL_2[:]}
	picks := [3][]int{PICK_SPKMEL_0[:], PICK_SPKMEL_1[:], PICK_SPKMEL_2[:]}
	worst_direct, worst_stored := 0.0, 0.0
	for u, k in UTTERANCES {
		m, mok := speaker.utterance_mel_file(utterance_path(u.path), speaker.ENCODER_BASE, context.temp_allocator)
		check(mok, "%s: utterance_mel_file failed", u.stem)
		if !mok {continue}
		e := real_error(m.data, refs[k], picks[k])
		check(e <= 1e-10, "%s: features differ from librosa by %.2e (relative)", u.stem, e)
		worst_direct = max(worst_direct, e)
		found := -1
		for cu, i in c.utterances {
			if cu.id == u.stem {found = i}
		}
		check(found >= 0, "%s: not in the cache", u.stem)
		if found < 0 {continue}
		sm, sok := speaker.cache_mel(&c, found, context.temp_allocator)
		check(sok, "%s: cache_mel failed", u.stem)
		if !sok {continue}
		es := real_error(sm.data, refs[k], picks[k])
		check(es <= 1e-6, "%s: stored features differ from librosa by %.2e (relative)", u.stem, es)
		worst_stored = max(worst_stored, es)
	}
	fmt.printfln("    %d utterances of %d speakers in %.0f s; features within %.1e of librosa, stored (float32) within %.1e", r.utterances, r.speakers, r.seconds, worst_direct, worst_stored)
}

// Reference values: python tools/ref/speaker_data_ref.py <data root>
// (summaries as in tests/dsp_test.odin, frames-major).
// 1272_128104_000003_000000.wav: 505 frames
// SPKMEL_0: picks at [0, 1, 2000, 20199]
REF_SPKMEL_0 := [?]f64{20200.0, 1217346.696549374, -450274.8069667628, 0.0, 11.512925464970229, -8.45859481935413, 0.0, -8.504906248326568, 0.0, -3.7751029157236338, 0.0, -11.512925464970229, 0.0}
PICK_SPKMEL_0 := [?]int{0, 1, 2000, 20199}
// 1462_170138_000001_000004.wav: 968 frames
// SPKMEL_1: picks at [0, 1, 2000, 38719]
REF_SPKMEL_1 := [?]f64{38720.0, 2512129.9074650463, -896980.469861535, 0.0, 11.512925464970229, -6.2097310689851595, 0.0, -8.16023469751166, 0.0, -5.9355039468421955, 0.0, -11.512925464970229, 0.0}
PICK_SPKMEL_1 := [?]int{0, 1, 2000, 38719}
// 1673_143396_000014_000010.wav: 931 frames
// SPKMEL_2: picks at [0, 1, 2000, 37239]
REF_SPKMEL_2 := [?]f64{37240.0, 2100127.167338721, -800980.1821573211, 0.0, 11.512925464970229, -6.517972242358532, 0.0, -8.756187860876125, 0.0, -6.317118548724881, 0.0, -11.512925464970229, 0.0}
PICK_SPKMEL_2 := [?]int{0, 1, 2000, 37239}
