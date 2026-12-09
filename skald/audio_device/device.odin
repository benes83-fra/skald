/*
Microphone recording and playback through vendor:miniaudio, into and from
the float64 sample buffers of `skald/audio`.

Like `skald/audio_decode` this package links the miniaudio C library, which
on macOS and Linux has to be built once (`make -C "$(odin root)/vendor/miniaudio/src"`).

A Recorder captures mono float32 audio on miniaudio's device thread into a
buffer guarded by a mutex; the caller starts it, stops it and takes the
samples. `play` plays samples and returns when they have been played. Both
take a backend: the system's default, or miniaudio's null backend, which
captures silence and plays nothing in real time (used by the tests, which
must run on machines without audio hardware).
*/
package audio_device

import "base:runtime"
import "core:strings"
import "core:sync"
import "core:time"
import ma "vendor:miniaudio"

Backend :: enum u8 {
	Default, // the platform's audio system (WASAPI, Core Audio, PulseAudio/ALSA, ...)
	Null, // miniaudio's null device: silence in, nothing out
}

// A capture device as the system lists it.
Device_Info :: struct {
	name:       string,
	is_default: bool,
}

// The capture devices of the backend (names allocated with `allocator`).
list_capture_devices :: proc(backend := Backend.Default, allocator := context.allocator) -> (devices: []Device_Info, ok: bool) {
	ctx: ma.context_type
	context_init(&ctx, backend) or_return
	defer ma.context_uninit(&ctx)
	infos: [^]ma.device_info
	count: u32
	if ma.context_get_devices(&ctx, nil, nil, &infos, &count) != .SUCCESS {
		return nil, false
	}
	devices = make([]Device_Info, count, allocator)
	for i in 0 ..< int(count) {
		devices[i] = {
			name       = strings.clone_from_cstring(cstring(&infos[i].name[0]), allocator),
			is_default = bool(infos[i].isDefault),
		}
	}
	return devices, true
}

device_infos_destroy :: proc(devices: []Device_Info, allocator := context.allocator) {
	for d in devices {delete(d.name, allocator)}
	delete(devices, allocator)
}

@(private)
context_init :: proc(ctx: ^ma.context_type, backend: Backend) -> bool {
	if backend == .Null {
		backends := [1]ma.backend{.null}
		return ma.context_init(&backends[0], 1, nil, ctx) == .SUCCESS
	}
	return ma.context_init(nil, 0, nil, ctx) == .SUCCESS
}

// A microphone recording in progress. Create with recorder_open, then
// recorder_start / recorder_stop (any number of takes), recorder_close.
Recorder :: struct {
	ctx:         ma.context_type,
	device:      ma.device,
	sample_rate: int,
	lock:        sync.Mutex,
	samples:     [dynamic]f32, // the current take, guarded by `lock`; on the heap allocator, which the device thread may use
	recording:   bool, // guarded by `lock`: the callback keeps samples only while true
	allocator:   runtime.Allocator,
}

// Opens the capture device `device_index` of list_capture_devices (-1: the
// system's default) for mono float32 at `sample_rate` (miniaudio converts
// from the device's own format). The recorder is heap-allocated because the
// device thread holds its address.
recorder_open :: proc(sample_rate := 48000, device_index := -1, backend := Backend.Default, allocator := context.allocator) -> (r: ^Recorder, ok: bool) {
	r = new(Recorder, allocator)
	r.allocator = allocator
	r.sample_rate = sample_rate
	r.samples = make([dynamic]f32, runtime.heap_allocator())
	if !context_init(&r.ctx, backend) {
		delete(r.samples)
		free(r, allocator)
		return nil, false
	}
	config := ma.device_config_init(.capture)
	config.capture.format = .f32
	config.capture.channels = 1
	config.sampleRate = u32(sample_rate)
	config.dataCallback = capture_callback
	config.pUserData = r
	if device_index >= 0 {
		infos: [^]ma.device_info
		count: u32
		if ma.context_get_devices(&r.ctx, nil, nil, &infos, &count) != .SUCCESS || device_index >= int(count) {
			ma.context_uninit(&r.ctx)
			delete(r.samples)
			free(r, allocator)
			return nil, false
		}
		config.capture.pDeviceID = &infos[device_index].id
	}
	if ma.device_init(&r.ctx, &config, &r.device) != .SUCCESS {
		ma.context_uninit(&r.ctx)
		delete(r.samples)
		free(r, allocator)
		return nil, false
	}
	return r, true
}

@(private)
capture_callback :: proc "c" (device: ^ma.device, output, input: rawptr, frame_count: u32) {
	r := (^Recorder)(device.pUserData)
	if r == nil || input == nil {return}
	context = runtime.default_context()
	context.allocator = runtime.heap_allocator()
	frames := ([^]f32)(input)[:frame_count]
	sync.mutex_lock(&r.lock)
	defer sync.mutex_unlock(&r.lock)
	if r.recording {
		append(&r.samples, ..frames)
	}
}

// Starts a new take (the samples of the previous one are dropped).
recorder_start :: proc(r: ^Recorder) -> bool {
	sync.mutex_lock(&r.lock)
	clear(&r.samples)
	r.recording = true
	sync.mutex_unlock(&r.lock)
	if !bool(ma.device_is_started(&r.device)) {
		return ma.device_start(&r.device) == .SUCCESS
	}
	return true
}

// Stops the take and returns its samples (float64, allocated with
// `allocator`). The device keeps running, so the next take starts at once.
recorder_stop :: proc(r: ^Recorder, allocator := context.allocator) -> []f64 {
	sync.mutex_lock(&r.lock)
	defer sync.mutex_unlock(&r.lock)
	r.recording = false
	out := make([]f64, len(r.samples), allocator)
	for v, i in r.samples {out[i] = f64(v)}
	clear(&r.samples)
	return out
}

// The number of samples of the take so far.
recorder_length :: proc(r: ^Recorder) -> int {
	sync.mutex_lock(&r.lock)
	defer sync.mutex_unlock(&r.lock)
	return len(r.samples)
}

recorder_close :: proc(r: ^Recorder) {
	if r == nil {return}
	ma.device_uninit(&r.device)
	ma.context_uninit(&r.ctx)
	delete(r.samples)
	free(r, r.allocator)
}

@(private)
Player :: struct {
	samples: []f32,
	at:      int, // guarded by lock
	lock:    sync.Mutex,
}

@(private)
playback_callback :: proc "c" (device: ^ma.device, output, input: rawptr, frame_count: u32) {
	p := (^Player)(device.pUserData)
	out := ([^]f32)(output)[:frame_count]
	sync.mutex_lock(&p.lock)
	defer sync.mutex_unlock(&p.lock)
	n := min(int(frame_count), len(p.samples) - p.at)
	for i in 0 ..< n {out[i] = p.samples[p.at + i]}
	for i in n ..< int(frame_count) {out[i] = 0}
	p.at += n
}

// Plays mono samples at `sample_rate` and returns when they have been played
// (on the null backend: as soon as its device has consumed them).
play :: proc(samples: []f64, sample_rate: int, backend := Backend.Default) -> bool {
	ctx: ma.context_type
	context_init(&ctx, backend) or_return
	defer ma.context_uninit(&ctx)
	p := Player {
		samples = make([]f32, len(samples), context.temp_allocator),
	}
	for v, i in samples {p.samples[i] = f32(clamp(v, -1, 1))}
	config := ma.device_config_init(.playback)
	config.playback.format = .f32
	config.playback.channels = 1
	config.sampleRate = u32(sample_rate)
	config.dataCallback = playback_callback
	config.pUserData = &p
	device: ma.device
	if ma.device_init(&ctx, &config, &device) != .SUCCESS {
		return false
	}
	defer ma.device_uninit(&device)
	if ma.device_start(&device) != .SUCCESS {
		return false
	}
	for {
		sync.mutex_lock(&p.lock)
		done := p.at >= len(p.samples)
		sync.mutex_unlock(&p.lock)
		if done {break}
		time.sleep(10 * time.Millisecond)
	}
	// let the last period reach the speaker
	time.sleep(150 * time.Millisecond)
	return true
}
