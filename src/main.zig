// Copyright © 2026, Halide Compression, LLC.
// All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
const std = @import("std");
const builtin = @import("builtin");
const c = @import("c");
const imgio = @import("simpleimgio");

const print = std.debug.print;

pub const Image = struct {
    width: usize,
    height: usize,
    channels: u8, // 1=Gray, 3=RGB, 4=RGBA
    data: []u8,

    pub fn deinit(self: *Image, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.* = undefined;
    }
};

pub fn loadPNG(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Image {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const buf = try allocator.alloc(u8, try file.length(io));
    defer allocator.free(buf);
    if (try file.readPositionalAll(io, buf, 0) != buf.len) return error.UnexpectedEof;

    const ctx = c.spng_ctx_new(0) orelse return error.FailedCreateContext;
    defer c.spng_ctx_free(ctx);
    if (c.spng_set_png_buffer(ctx, buf.ptr, buf.len) != 0) return error.SetBufferFailed;
    var ihdr: c.struct_spng_ihdr = undefined;
    if (c.spng_get_ihdr(ctx, &ihdr) != 0) return error.GetHeaderFailed;

    var out_size: usize = 0;
    if (c.spng_decoded_image_size(ctx, c.SPNG_FMT_RGB8, &out_size) != 0) return error.ImageSizeFailed;
    const out_buf = try allocator.alloc(u8, out_size);
    errdefer allocator.free(out_buf);
    if (c.spng_decode_image(ctx, out_buf.ptr, out_size, c.SPNG_FMT_RGB8, 0) != 0) return error.DecodeFailed;

    return .{ .width = ihdr.width, .height = ihdr.height, .channels = 3, .data = out_buf };
}

fn hasExtension(path: []const u8, ext: []const u8) bool {
    return path.len >= ext.len and std.ascii.eqlIgnoreCase(path[path.len - ext.len ..], ext);
}

fn loadImage(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Image {
    if (hasExtension(path, ".png")) return loadPNG(allocator, io, path);
    var decoded = if (hasExtension(path, ".qoi"))
        try imgio.decodeQoiFile(io, allocator, path)
    else if (hasExtension(path, ".pbm") or hasExtension(path, ".pgm") or hasExtension(path, ".ppm") or
        hasExtension(path, ".pnm") or hasExtension(path, ".pam"))
        try imgio.decodePnmFile(io, allocator, path)
    else
        return error.UnsupportedFileFormat;
    defer decoded.deinit(allocator);

    var eight = try decoded.to8Bit(allocator);
    errdefer eight.deinit(allocator);
    switch (eight.kind) {
        .bitmap, .grayscale, .rgb, .rgba => return .{ .width = eight.width, .height = eight.height, .channels = eight.depth, .data = eight.data },
        .grayscale_alpha => {
            const pixels = try std.math.mul(usize, eight.width, eight.height);
            if (eight.data.len != pixels * 2) return error.BadImageData;
            const data = try allocator.alloc(u8, pixels);
            errdefer allocator.free(data);
            for (0..pixels) |i| data[i] = eight.data[i * 2];
            defer eight.deinit(allocator);
            return .{ .width = eight.width, .height = eight.height, .channels = 1, .data = data };
        },
        .pam => return error.UnsupportedPamDepth,
    }
}

pub fn toRGB8(allocator: std.mem.Allocator, img: Image) ![]u8 {
    const pixels = try std.math.mul(usize, img.width, img.height);
    if (img.data.len != try std.math.mul(usize, pixels, img.channels)) return error.BadImageData;
    const rgb = try allocator.alloc(u8, try std.math.mul(usize, pixels, 3));
    errdefer allocator.free(rgb);
    switch (img.channels) {
        3 => @memcpy(rgb, img.data),
        4 => {
            var i: usize = 0;
            while (i + 4 <= pixels) : (i += 4) {
                const v: @Vector(16, u8) = img.data[i * 4 ..][0..16].*;
                rgb[i * 3 ..][0..12].* = @shuffle(u8, v, undefined, [12]i32{ 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14 });
            }
            while (i < pixels) : (i += 1) @memcpy(rgb[i * 3 ..][0..3], img.data[i * 4 ..][0..3]);
        },
        1 => {
            var i: usize = 0;
            while (i + 4 <= pixels) : (i += 4) {
                const v: @Vector(4, u8) = img.data[i..][0..4].*;
                rgb[i * 3 ..][0..12].* = @shuffle(u8, v, undefined, [12]i32{ 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3 });
            }
            while (i < pixels) : (i += 1) @memset(rgb[i * 3 ..][0..3], img.data[i]);
        },
        else => return error.UnsupportedChannelCount,
    }
    return rgb;
}

const FastYuvRgbConverter = struct {
    const Vec8 = @Vector(8, f32);
    const MAX_WORKERS = 16;

    allocator: std.mem.Allocator,
    io: std.Io,
    width: usize,
    height: usize,
    gamma: [4097]f32,
    worker_count: usize,
    workers: [MAX_WORKERS]std.Thread = undefined,
    mutex: std.Io.Mutex = .init,
    work_cond: std.Io.Condition = .init,
    done_cond: std.Io.Condition = .init,
    generation: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    next_task: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    remaining: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    task_total: usize = 0,
    strips_per_frame: usize = 1,
    cur_frames: [2]imgio.YuvFrame = undefined,
    cur_rgbs: [2][]f32 = undefined,
    scratch: [MAX_WORKERS + 1][]f32 = undefined,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, width: usize, height: usize, threads: c_uint) !*FastYuvRgbConverter {
        if (width == 0 or height == 0) return error.InvalidDimensions;
        const self = try allocator.create(FastYuvRgbConverter);
        errdefer allocator.destroy(self);

        const cpu_cnt = std.Thread.getCpuCount() catch 4;
        const req = @max(@as(usize, 1), @min(if (threads == 0) cpu_cnt else @as(usize, threads), MAX_WORKERS + 1));
        const worker_count: usize = if (width * height >= 16384 and req > 1) req - 1 else 0;
        self.* = .{ .allocator = allocator, .io = io, .width = width, .height = height, .gamma = undefined, .worker_count = 0 };

        const exp_val: f32 = if (height > 650) 2.4 else 2.6;
        for (&self.gamma, 0..) |*v, i| v.* = std.math.pow(f32, @as(f32, @floatFromInt(i)) / 4096.0, exp_val);

        // Only the caller's scratch is required. The scorer may already own
        // all available threads, so unwind a partial pool and convert serially.
        self.scratch[0] = try allocator.alloc(f32, width * 8);
        for (0..worker_count) |k| {
            self.scratch[k + 1] = allocator.alloc(f32, width * 8) catch break;
            self.workers[k] = std.Thread.spawn(.{}, workerMain, .{ self, k + 1 }) catch {
                allocator.free(self.scratch[k + 1]);
                break;
            };
            self.worker_count += 1;
        }
        if (self.worker_count != worker_count) self.stopWorkers();
        return self;
    }

    fn stopWorkers(self: *FastYuvRgbConverter) void {
        if (self.worker_count == 0) return;
        self.mutex.lockUncancelable(self.io);
        self.stop.store(true, .release);
        self.work_cond.broadcast(self.io);
        self.mutex.unlock(self.io);
        for (0..self.worker_count) |k| {
            self.workers[k].join();
            self.allocator.free(self.scratch[k + 1]);
        }
        self.worker_count = 0;
    }

    pub fn deinit(self: *FastYuvRgbConverter) void {
        self.stopWorkers();
        self.allocator.free(self.scratch[0]);
        self.allocator.destroy(self);
    }

    inline fn cubicWeights(t: f32) [4]f32 {
        const t2 = t * t;
        const t3 = t2 * t;
        return .{ -0.5 * t + t2 - 0.5 * t3, 1.0 - 2.5 * t2 + 1.5 * t3, 0.5 * t + 2.0 * t2 - 1.5 * t3, -0.5 * t2 + 0.5 * t3 };
    }

    inline fn sampleVal(plane: []const u8, i: usize, comptime bytes: usize) f32 {
        return @floatFromInt(if (bytes == 1) @as(u16, plane[i]) else std.mem.readInt(u16, plane[i * 2 ..][0..2], .little));
    }

    inline fn loadSamples8(ptr: [*]const u8, idx: usize, comptime bytes: usize) Vec8 {
        if (bytes == 1) {
            const raw: @Vector(8, u8) = (ptr + idx)[0..8].*;
            return @floatFromInt(raw);
        }
        var raw: @Vector(8, u16) = @as([*]align(1) const u16, @ptrCast(ptr + idx * 2))[0..8].*;
        if (comptime builtin.cpu.arch.endian() == .big) raw = @byteSwap(raw);
        return @floatFromInt(raw);
    }

    inline fn storeInterleaved8(dst: [*]f32, even: Vec8, odd: Vec8) void {
        dst[0..8].* = @shuffle(f32, even, odd, [8]i32{ 0, -1, 1, -2, 2, -3, 3, -4 });
        dst[8..16].* = @shuffle(f32, even, odd, [8]i32{ 4, -5, 5, -6, 6, -7, 7, -8 });
    }

    inline fn storeRgb8(dst: [*]f32, r: Vec8, g: Vec8, b: Vec8) void {
        const rg0 = @shuffle(f32, r, g, [8]i32{ 0, -1, 1, -2, 2, -3, 3, -4 });
        const rg1 = @shuffle(f32, r, g, [8]i32{ 4, -5, 5, -6, 6, -7, 7, -8 });
        dst[0..8].* = @shuffle(f32, rg0, b, [8]i32{ 0, 1, -1, 2, 3, -2, 4, 5 });
        const mid = @shuffle(f32, rg0, b, [8]i32{ -3, 6, 7, -4, -5, -6, -7, -8 });
        dst[8..16].* = @shuffle(f32, mid, rg1, [8]i32{ 0, 1, 2, 3, -1, -2, 4, -3 });
        dst[16..24].* = @shuffle(f32, rg1, b, [8]i32{ 3, -6, 4, 5, -7, 6, 7, -8 });
    }

    inline fn upsampleRangeScalar(
        plane: []const u8, row_off: usize, cw_i: isize, comptime bytes: usize,
        coff: f32, cscale: f32, center: bool, out: []f32, x0: usize, x1: usize,
    ) void {
        for (x0..x1) |xx| {
            const pos = (@as(f32, @floatFromInt(xx)) - @as(f32, if (center) 0.5 else 0.0)) * 0.5;
            const base: isize = @intFromFloat(@floor(pos));
            const w4 = cubicWeights(pos - @floor(pos));
            var sum: f32 = 0;
            inline for (0..4) |k| {
                const x: usize = @intCast(std.math.clamp(base + @as(isize, k) - 1, 0, cw_i - 1));
                sum += w4[k] * (sampleVal(plane, row_off + x, bytes) - coff) * cscale;
            }
            out[xx] = sum;
        }
    }

    fn upsampleChromaRow(
        comptime bytes: usize, plane: []const u8, crow: usize, cw: usize, width: usize,
        coff: f32, cscale: f32, center: bool, out: []f32,
    ) void {
        const row_off = crow * cw;
        const cw_i: isize = @intCast(cw);
        if (cw < 12) {
            upsampleRangeScalar(plane, row_off, cw_i, bytes, coff, cscale, center, out, 0, width);
            return;
        }
        const vcscale: Vec8 = @splat(cscale);
        const vcoff: Vec8 = @splat(coff);
        const j_start: usize = if (center) 2 else 1;
        const j_end: usize = cw - 2;
        upsampleRangeScalar(plane, row_off, cw_i, bytes, coff, cscale, center, out, 0, @min(width, j_start * 2));
        var j = j_start;
        if (!center) {
            const w_m: Vec8 = @splat(-0.0625);
            const w_p: Vec8 = @splat(0.5625);
            while (j + 8 <= j_end and (j + 8) * 2 <= width) : (j += 8) {
                const c_m1 = (loadSamples8(plane.ptr, row_off + j - 1, bytes) - vcoff) * vcscale;
                const c_0 = (loadSamples8(plane.ptr, row_off + j, bytes) - vcoff) * vcscale;
                const c_p1 = (loadSamples8(plane.ptr, row_off + j + 1, bytes) - vcoff) * vcscale;
                const c_p2 = (loadSamples8(plane.ptr, row_off + j + 2, bytes) - vcoff) * vcscale;
                storeInterleaved8(out.ptr + j * 2, c_0, @mulAdd(Vec8, c_0 + c_p1, w_p, (c_m1 + c_p2) * w_m));
            }
        } else {
            const w0e: Vec8 = @splat(-3.0 / 128.0);
            const w1e: Vec8 = @splat(29.0 / 128.0);
            const w2e: Vec8 = @splat(111.0 / 128.0);
            const w3e: Vec8 = @splat(-9.0 / 128.0);
            while (j + 8 <= j_end and (j + 8) * 2 <= width) : (j += 8) {
                const c_m2 = (loadSamples8(plane.ptr, row_off + j - 2, bytes) - vcoff) * vcscale;
                const c_m1 = (loadSamples8(plane.ptr, row_off + j - 1, bytes) - vcoff) * vcscale;
                const c_0 = (loadSamples8(plane.ptr, row_off + j, bytes) - vcoff) * vcscale;
                const c_p1 = (loadSamples8(plane.ptr, row_off + j + 1, bytes) - vcoff) * vcscale;
                const c_p2 = (loadSamples8(plane.ptr, row_off + j + 2, bytes) - vcoff) * vcscale;
                const even = @mulAdd(Vec8, c_m2, w0e, @mulAdd(Vec8, c_m1, w1e, @mulAdd(Vec8, c_0, w2e, c_p1 * w3e)));
                const odd = @mulAdd(Vec8, c_m1, w3e, @mulAdd(Vec8, c_0, w2e, @mulAdd(Vec8, c_p1, w1e, c_p2 * w0e)));
                storeInterleaved8(out.ptr + j * 2, even, odd);
            }
        }
        upsampleRangeScalar(plane, row_off, cw_i, bytes, coff, cscale, center, out, j * 2, width);
    }

    inline fn lookupGamma(self: *const FastYuvRgbConverter, value: f32) f32 {
        const x = std.math.clamp(value, 0.0, 1.0) * 4096.0;
        const i: usize = @min(@as(usize, @intFromFloat(x)), 4095);
        return self.gamma[i] + (x - @as(f32, @floatFromInt(i))) * (self.gamma[i + 1] - self.gamma[i]);
    }

    inline fn lookupGamma8(self: *const FastYuvRgbConverter, x8: Vec8) Vec8 {
        const idx8: @Vector(8, u32) = @min(@as(@Vector(8, u32), @intFromFloat(x8)), @as(@Vector(8, u32), @splat(4095)));
        const frac = x8 - @as(Vec8, @floatFromInt(idx8));
        var lo: [8]f32 = undefined;
        var hi: [8]f32 = undefined;
        inline for (0..8) |k| {
            const idx: usize = idx8[k];
            lo[k] = self.gamma[idx];
            hi[k] = self.gamma[idx + 1];
        }
        const vlo: Vec8 = lo;
        const vhi: Vec8 = hi;
        return @mulAdd(Vec8, vhi - vlo, frac, vlo);
    }

    fn convertStripTyped(self: *const FastYuvRgbConverter, comptime bytes: usize, frame: imgio.YuvFrame, rgb: []f32, y_start: usize, y_end: usize, worker_id: usize) void {
        const width = self.width;
        const height = self.height;
        const bits: u5 = @intCast(@backingInt(frame.bit_depth));
        const cw = (width + 1) / 2;
        const ch = (height + 1) / 2;
        const ch_i: isize = @intCast(ch);
        const full = frame.color_range == .full;
        const scale: f32 = @floatFromInt(@as(u32, 1) << (bits - 8));
        const peak: f32 = @floatFromInt((@as(u32, 1) << bits) - 1);
        const yoff: f32 = if (full) 0 else 16 * scale;
        const yscale: f32 = 1.0 / (if (full) peak else 219 * scale);
        const coff: f32 = if (full) peak * 0.5 else 128 * scale;
        const cscale: f32 = 1.0 / (if (full) peak else 224 * scale);
        const center = frame.chroma_location == .center;
        const top = frame.chroma_location == .top_left;
        const is_sd = height <= 650;

        const kr: f32 = if (!is_sd) 0.2126 else 0.299;
        const kb: f32 = if (!is_sd) 0.0722 else 0.114;
        const r_v: f32 = 2.0 * (1.0 - kr);
        const b_u: f32 = 2.0 * (1.0 - kb);
        const inv_kg: f32 = 1.0 / (1.0 - kr - kb);
        const g_u: f32 = -kb * b_u * inv_kg;
        const g_v: f32 = -kr * r_v * inv_kg;

        const scratch = self.scratch[worker_id];
        var u_ring: [4][]f32 = undefined;
        var v_ring: [4][]f32 = undefined;
        for (0..4) |k| {
            u_ring[k] = scratch[k * width .. (k + 1) * width];
            v_ring[k] = scratch[(4 + k) * width .. (5 + k) * width];
        }
        var cached_row: [4]isize = .{ -1, -1, -1, -1 };

        const vyoff: Vec8 = @splat(yoff);
        const vyscale: Vec8 = @splat(yscale);
        const vr_v: Vec8 = @splat(r_v);
        const vb_u: Vec8 = @splat(b_u);
        const vg_u: Vec8 = @splat(g_u);
        const vg_v: Vec8 = @splat(g_v);
        const vzero: Vec8 = @splat(0.0);
        const vone: Vec8 = @splat(1.0);
        const v4096: Vec8 = @splat(4096.0);

        for (y_start..y_end) |yy| {
            const pos = (@as(f32, @floatFromInt(yy)) - @as(f32, if (top) 0.0 else 0.5)) * 0.5;
            const base: isize = @intFromFloat(@floor(pos));
            const vw = cubicWeights(pos - @floor(pos));
            var ur: [4][]f32 = undefined;
            var vr: [4][]f32 = undefined;
            inline for (0..4) |k| {
                const crow: usize = @intCast(std.math.clamp(base + @as(isize, k) - 1, 0, ch_i - 1));
                const slot = crow & 3;
                if (cached_row[slot] != @as(isize, @intCast(crow))) {
                    upsampleChromaRow(bytes, frame.u, crow, cw, width, coff, cscale, center, u_ring[slot]);
                    upsampleChromaRow(bytes, frame.v, crow, cw, width, coff, cscale, center, v_ring[slot]);
                    cached_row[slot] = @intCast(crow);
                }
                ur[k] = u_ring[slot];
                vr[k] = v_ring[slot];
            }

            const w0: Vec8 = @splat(vw[0]);
            const w1: Vec8 = @splat(vw[1]);
            const w2: Vec8 = @splat(vw[2]);
            const w3: Vec8 = @splat(vw[3]);
            const row_off = yy * width;
            const dst_row = rgb[row_off * 3 .. (row_off + width) * 3];

            var xx: usize = 0;
            while (xx + 8 <= width) : (xx += 8) {
                const vu = @mulAdd(Vec8, ur[0][xx..][0..8].*, w0, @mulAdd(Vec8, ur[1][xx..][0..8].*, w1, @mulAdd(Vec8, ur[2][xx..][0..8].*, w2, ur[3][xx..][0..8].* * w3)));
                const vv = @mulAdd(Vec8, vr[0][xx..][0..8].*, w0, @mulAdd(Vec8, vr[1][xx..][0..8].*, w1, @mulAdd(Vec8, vr[2][xx..][0..8].*, w2, vr[3][xx..][0..8].* * w3)));
                const y8 = (loadSamples8(frame.y.ptr, row_off + xx, bytes) - vyoff) * vyscale;
                var lr = self.lookupGamma8(@min(@max(@mulAdd(Vec8, vr_v, vv, y8), vzero), vone) * v4096);
                var lg = self.lookupGamma8(@min(@max(@mulAdd(Vec8, vg_u, vu, @mulAdd(Vec8, vg_v, vv, y8)), vzero), vone) * v4096);
                var lb = self.lookupGamma8(@min(@max(@mulAdd(Vec8, vb_u, vu, y8), vzero), vone) * v4096);
                if (is_sd) {
                    const r0 = lr;
                    const g0 = lg;
                    const b0 = lb;
                    lr = @mulAdd(Vec8, r0, @splat(1.04375680), @mulAdd(Vec8, g0, @splat(-0.0439694773), b0 * @as(Vec8, @splat(-0.0000922670094))));
                    lg = @mulAdd(Vec8, r0, @splat(0.000131826807), @mulAdd(Vec8, g0, @splat(0.999990747), b0 * @as(Vec8, @splat(0.00000768246702))));
                    lb = @mulAdd(Vec8, r0, @splat(0.0000418516525), @mulAdd(Vec8, g0, @splat(0.0118355748), b0 * @as(Vec8, @splat(0.988007223))));
                }
                storeRgb8(dst_row.ptr + xx * 3, lr, lg, lb);
            }
            while (xx < width) : (xx += 1) {
                const u = vw[0] * ur[0][xx] + vw[1] * ur[1][xx] + vw[2] * ur[2][xx] + vw[3] * ur[3][xx];
                const v = vw[0] * vr[0][xx] + vw[1] * vr[1][xx] + vw[2] * vr[2][xx] + vw[3] * vr[3][xx];
                const y = (sampleVal(frame.y, row_off + xx, bytes) - yoff) * yscale;
                const lr = self.lookupGamma(y + r_v * v);
                const lg = self.lookupGamma(y + g_u * u + g_v * v);
                const lb = self.lookupGamma(y + b_u * u);
                const o = xx * 3;
                if (!is_sd) {
                    dst_row[o] = lr;
                    dst_row[o + 1] = lg;
                    dst_row[o + 2] = lb;
                } else {
                    dst_row[o] = 1.04375680 * lr - 0.0439694773 * lg - 0.0000922670094 * lb;
                    dst_row[o + 1] = 0.000131826807 * lr + 0.999990747 * lg + 0.00000768246702 * lb;
                    dst_row[o + 2] = 0.0000418516525 * lr + 0.0118355748 * lg + 0.988007223 * lb;
                }
            }
        }
    }

    fn convertStrip(self: *const FastYuvRgbConverter, frame: imgio.YuvFrame, rgb: []f32, y_start: usize, y_end: usize, worker_id: usize) void {
        if (@backingInt(frame.bit_depth) == 8) self.convertStripTyped(1, frame, rgb, y_start, y_end, worker_id) else self.convertStripTyped(2, frame, rgb, y_start, y_end, worker_id);
    }

    fn runTasks(self: *FastYuvRgbConverter, worker_id: usize) void {
        const spf = self.strips_per_frame;
        while (true) {
            const tid = self.next_task.fetchAdd(1, .monotonic);
            if (tid >= self.task_total) break;
            const fi = tid / spf;
            const sid = tid - fi * spf;
            const y0 = (sid * self.height) / spf;
            const y1 = ((sid + 1) * self.height) / spf;
            if (y0 < y1) self.convertStrip(self.cur_frames[fi], self.cur_rgbs[fi], y0, y1, worker_id);
        }
    }

    fn workerMain(self: *FastYuvRgbConverter, worker_id: usize) void {
        var seen_gen: u32 = 0;
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.generation.load(.acquire) == seen_gen and !self.stop.load(.acquire))
                self.work_cond.waitUncancelable(self.io, &self.mutex);
            if (self.stop.load(.acquire)) {
                self.mutex.unlock(self.io);
                return;
            }
            seen_gen = self.generation.load(.acquire);
            self.mutex.unlock(self.io);
            self.runTasks(worker_id);
            if (self.remaining.fetchSub(1, .acq_rel) == 1) {
                self.mutex.lockUncancelable(self.io);
                self.done_cond.broadcast(self.io);
                self.mutex.unlock(self.io);
            }
        }
    }

    fn validateFrame(self: *const FastYuvRgbConverter, frame: imgio.YuvFrame, rgb: []f32) !void {
        if (frame.width != self.width or frame.height != self.height) return error.DimensionMismatch;
        if (frame.chroma != .yuv420) return error.UnsupportedChroma;
        if (rgb.len != self.width * self.height * 3) return error.BadImageData;
        const bytes: usize = if (@backingInt(frame.bit_depth) == 8) 1 else 2;
        const cw = (self.width + 1) / 2;
        const ch = (self.height + 1) / 2;
        if (frame.y.len != self.width * self.height * bytes or frame.u.len != cw * ch * bytes or frame.v.len != cw * ch * bytes) return error.BadPlaneSize;
    }

    pub fn convertPair(self: *FastYuvRgbConverter, ref_frame: imgio.YuvFrame, ref_rgb: []f32, dis_frame: imgio.YuvFrame, dis_rgb: []f32) !void {
        try self.validateFrame(ref_frame, ref_rgb);
        try self.validateFrame(dis_frame, dis_rgb);
        if (self.worker_count == 0) {
            self.convertStrip(ref_frame, ref_rgb, 0, self.height, 0);
            self.convertStrip(dis_frame, dis_rgb, 0, self.height, 0);
            return;
        }
        const spf = @max(@as(usize, 1), @min(self.height / 16, (self.worker_count + 1) * 2));
        self.cur_frames = .{ ref_frame, dis_frame };
        self.cur_rgbs = .{ ref_rgb, dis_rgb };
        self.strips_per_frame = spf;
        self.task_total = spf * 2;
        self.next_task.store(0, .monotonic);
        self.remaining.store(self.worker_count, .release);

        self.mutex.lockUncancelable(self.io);
        _ = self.generation.fetchAdd(1, .release);
        self.work_cond.broadcast(self.io);
        self.mutex.unlock(self.io);

        self.runTasks(0);

        if (self.remaining.load(.acquire) > 0) {
            self.mutex.lockUncancelable(self.io);
            while (self.remaining.load(.acquire) > 0) self.done_cond.waitUncancelable(self.io, &self.mutex);
            self.mutex.unlock(self.io);
        }
    }
};

const ModelEntry = struct { keys: []const []const u8, model: c.FcvvdpDisplayModel, label: []const u8 };
const DISPLAY_MODELS = [_]ModelEntry{
    .{ .keys = &.{ "fhd", "standard_fhd" }, .model = c.CVVDP_DISPLAY_STANDARD_FHD, .label = "Standard FHD (24\", 200 cd/m², office lighting)" },
    .{ .keys = &.{ "4k", "standard_4k" }, .model = c.CVVDP_DISPLAY_STANDARD_4K, .label = "Standard 4K (30\", 200 cd/m², office lighting)" },
    .{ .keys = &.{ "hdr_pq", "standard_hdr_pq" }, .model = c.CVVDP_DISPLAY_STANDARD_HDR_PQ, .label = "Standard HDR PQ (30\" 4K, 1500 cd/m², low light)" },
    .{ .keys = &.{ "hdr_hlg", "standard_hdr_hlg" }, .model = c.CVVDP_DISPLAY_STANDARD_HDR_HLG, .label = "Standard HDR HLG (30\" 4K, 1500 cd/m², low light)" },
    .{ .keys = &.{ "hdr_linear", "standard_hdr_linear" }, .model = c.CVVDP_DISPLAY_STANDARD_HDR_LINEAR, .label = "Standard HDR Linear (30\" 4K, 1500 cd/m², low light)" },
    .{ .keys = &.{ "hdr_dark", "standard_hdr_linear_dark" }, .model = c.CVVDP_DISPLAY_STANDARD_HDR_DARK, .label = "Standard HDR Dark (30\" 4K, 1500 cd/m², dark room)" },
    .{ .keys = &.{ "hdr_zoom", "standard_hdr_linear_zoom" }, .model = c.CVVDP_DISPLAY_STANDARD_HDR_LINEAR_ZOOM, .label = "Standard HDR Zoom (30\" 4K, 10000 cd/m², close viewing)" },
    .{ .keys = &.{"standard_hmd"}, .model = c.CVVDP_DISPLAY_STANDARD_HMD, .label = "Standard HMD (110° FOV, 1440x1600)" },
    .{ .keys = &.{"standard_phone"}, .model = c.CVVDP_DISPLAY_STANDARD_PHONE, .label = "Standard Phone (6\", 500 cd/m²)" },
    .{ .keys = &.{"sdr_4k_30"}, .model = c.CVVDP_DISPLAY_SDR_4K_30, .label = "SDR 4K 30\" (100 cd/m², office lighting)" },
    .{ .keys = &.{"sdr_fhd_24"}, .model = c.CVVDP_DISPLAY_SDR_FHD_24, .label = "SDR FHD 24\" (100 cd/m², office lighting)" },
    .{ .keys = &.{"htc_vive_pro"}, .model = c.CVVDP_DISPLAY_HTC_VIVE_PRO, .label = "HTC Vive Pro" },
    .{ .keys = &.{"iphone_12_pro"}, .model = c.CVVDP_DISPLAY_IPHONE_12_PRO, .label = "iPhone 12 Pro" },
    .{ .keys = &.{"iphone_14_pro"}, .model = c.CVVDP_DISPLAY_IPHONE_14_PRO, .label = "iPhone 14 Pro" },
    .{ .keys = &.{"iphone_14_pro_vert"}, .model = c.CVVDP_DISPLAY_IPHONE_14_PRO_VERT, .label = "iPhone 14 Pro Vertical" },
    .{ .keys = &.{"iphone_14_pro_hdr"}, .model = c.CVVDP_DISPLAY_IPHONE_14_PRO_HDR, .label = "iPhone 14 Pro HDR" },
    .{ .keys = &.{"iphone_14_pro_hdr_vert"}, .model = c.CVVDP_DISPLAY_IPHONE_14_PRO_HDR_VERT, .label = "iPhone 14 Pro HDR Vertical" },
    .{ .keys = &.{"ipad_pro_12_9"}, .model = c.CVVDP_DISPLAY_IPAD_PRO_12_9, .label = "iPad Pro 12.9" },
    .{ .keys = &.{"macbook_pro_16"}, .model = c.CVVDP_DISPLAY_MACBOOK_PRO_16, .label = "MacBook Pro 16" },
    .{ .keys = &.{"lg_oled_2017_sdr"}, .model = c.CVVDP_DISPLAY_LG_OLED_2017_SDR, .label = "LG OLED 2017 SDR" },
    .{ .keys = &.{"lg_oled_2017_hdr"}, .model = c.CVVDP_DISPLAY_LG_OLED_2017_HDR, .label = "LG OLED 2017 HDR" },
    .{ .keys = &.{"eizo_CG3146"}, .model = c.CVVDP_DISPLAY_EIZO_CG3146, .label = "EIZO Prominence CG3146 31\"" },
    .{ .keys = &.{"65inch_hdr_pq_4knit"}, .model = c.CVVDP_DISPLAY_65INCH_HDR_PQ_4KNIT, .label = "65-inch HDR PQ 4Knit" },
    .{ .keys = &.{ "65inch_hdr_pq_2Knit", "65inch_hdr_pq_2knit" }, .model = c.CVVDP_DISPLAY_65INCH_HDR_PQ_2KNIT, .label = "65-inch HDR PQ 2Knit" },
    .{ .keys = &.{ "65inch_hdr_pq_1Knit", "65inch_hdr_pq_1knit" }, .model = c.CVVDP_DISPLAY_65INCH_HDR_PQ_1KNIT, .label = "65-inch HDR PQ 1Knit" },
    .{ .keys = &.{"lg_oled_2026_hdr_pq"}, .model = c.CVVDP_DISPLAY_LG_OLED_2026_HDR_PQ, .label = "65-inch LG OLED G6 2026 HDR" },
    .{ .keys = &.{ "mcos", "cid22_mcos" }, .model = c.CVVDP_DISPLAY_CID22_MCOS, .label = "MCOS-tuned HDR (30\" 4K, 10000 cd/m², 0.45m viewing)" },
};

fn parseDisplayModel(name: []const u8) !c.FcvvdpDisplayModel {
    for (DISPLAY_MODELS) |m| for (m.keys) |k| if (std.mem.eql(u8, name, k)) return m.model;
    return error.InvalidDisplayModel;
}

fn displayModelName(model: c.FcvvdpDisplayModel) []const u8 {
    for (DISPLAY_MODELS) |m| if (m.model == model) return m.label;
    return "Unknown";
}

fn printResults(result: c.FcvvdpResult, ref_path: []const u8, dis_path: []const u8, width: usize, height: usize, frames: ?usize, verbose: bool, json_output: bool) void {
    if (json_output) {
        print("{{\n  \"jod\": {d:.6},\n  \"quality\": {d:.6},\n  \"reference\": {f},\n  \"distorted\": {f},\n  \"width\": {d},\n  \"height\": {d}", .{ result.jod, result.quality, std.json.fmt(ref_path, .{}), std.json.fmt(dis_path, .{}), width, height });
        if (frames) |f| print(",\n  \"frames\": {d}", .{f});
        print("\n}}", .{});
        return;
    }
    if (!verbose) {
        print("JOD: {d:.4}\n", .{result.jod});
        return;
    }
    print("\nResults:\n", .{});
    if (frames) |f| print("  Frames:       {d}\n", .{f});
    print("  JOD Score:    {d:.4}\n  Quality (Q):  {d:.4}\n\nInterpretation: ", .{ result.jod, result.quality });
    if (result.jod >= 9.5) print("{s} are virtually identical\n", .{if (frames != null) "Videos" else "Images"})
    else if (result.jod >= 9.0) print("Barely visible difference\n", .{})
    else if (result.jod >= 8.0) print("Slight visible difference\n", .{})
    else if (result.jod >= 7.0) print("Noticeable but acceptable difference\n", .{})
    else if (result.jod >= 5.0) print("Clearly visible, somewhat annoying difference\n", .{})
    else if (result.jod >= 3.0) print("Very visible, annoying difference\n", .{})
    else print("Large, unacceptable difference\n", .{});
}

fn printUsage() void {
    print(
        \\
        \\usage: fcvvdp [options] <reference> <distorted>
        \\
        \\compare two images/videos using the CVVDP perceptual quality metric
        \\
        \\options:
        \\  -m, --model <name>
        \\      display model to use: fhd, 4k, hdr_pq, hdr_hlg, hdr_linear,
        \\      hdr_dark, hdr_zoom, mcos or preset JSON keys; default: fhd
        \\  -t, --threads u8
        \\      task thread count (0=auto..INT_MAX); default 0
        \\  -v, --verbose
        \\      show verbose output with display parameters
        \\  -j, --json
        \\      output result as JSON
        \\  -h, --help
        \\      show this help message
        \\
        \\
    , .{});
    print("\x1b[37msRGB PNG, PNM/PAM, QOI, or Y4M input expected\x1b[0m\n", .{});
}

fn validateDimensions(w: usize, h: usize) !void {
    if (w == 0 or h == 0 or w > std.math.maxInt(c_int) / 32 or h > std.math.maxInt(c_int) / 32 or
        w > (std.math.maxInt(c_int) - 16) / h) return error.InvalidDimensions;
}

fn makeCvvdpImage(ptr: *const anyopaque, w: usize, h: usize, stride: usize, fmt: c_uint, cs: c_uint) c.FcvvdpImage {
    return .{ .data = ptr, .width = @intCast(w), .height = @intCast(h), .stride = @intCast(stride), .format = fmt, .colorspace = cs };
}

test "HDR video preserves a near-black checkerboard against a bright reference" {
    const side = 128;
    const bright: [side * side * 3]u8 = @splat(200);
    var dark: [side * side][3]u8 = undefined;
    for (&dark, 0..) |*rgb, i| {
        const x = i % side;
        const y = i / side;
        @memset(rgb, @intCast(((x / 8) ^ (y / 8)) & 1));
    }
    const ref = makeCvvdpImage(&bright, side, side, 0, c.CVVDP_PIXEL_FORMAT_RGB_UINT8, c.CVVDP_COLORSPACE_SRGB);
    const dis = makeCvvdpImage(&dark, side, side, 0, c.CVVDP_PIXEL_FORMAT_RGB_UINT8, c.CVVDP_COLORSPACE_SRGB);
    var ctx: ?*c.FcvvdpCtx = null;
    try std.testing.expect(c.cvvdp_create(side, side, 30, c.CVVDP_DISPLAY_STANDARD_HDR_LINEAR, 1, null, &ctx) == c.CVVDP_OK);
    defer c.cvvdp_destroy(ctx);
    // Full-precision scores for the first frame and the temporally pooled pair.
    for ([_]f64{ 3.98796, -0.01233 }) |expected| {
        var result: c.FcvvdpResult = undefined;
        try std.testing.expect(c.cvvdp_process_frame(ctx, &ref, &dis, &result) == c.CVVDP_OK);
        try std.testing.expectApproxEqAbs(expected, result.jod, 0.005);
    }
}

test "dark SDR and HDR flicker survives temporal filtering" {
    // Linear gray equivalents of limited-range 16-bit Y codes 59065, 9975 and 9978.
    try expectFlicker(c.CVVDP_DISPLAY_STANDARD_FHD, 0.9500091, .{ 0.0028419104, 0.0028456825 }, 9.88635);
    try expectFlicker(c.CVVDP_DISPLAY_STANDARD_HDR_LINEAR, 10, .{ 0.000499775, 0.000500225 }, 9.86301);
}

fn expectFlicker(model: c_uint, reference: f32, levels: [2]f32, expected: f64) !void {
    const side = 17; // Exercise SIMD blocks and the scalar tail.
    const bright: [side * side * 3]f32 = @splat(reference);
    var dark: [bright.len]f32 = undefined;
    const ref = makeCvvdpImage(&bright, side, side, 0, c.CVVDP_PIXEL_FORMAT_RGB_FLOAT, c.CVVDP_COLORSPACE_LINEAR);
    var dis = ref;
    dis.data = &dark;
    var ctx: ?*c.FcvvdpCtx = null;
    try std.testing.expect(c.cvvdp_create(side, side, 30, model, 1, null, &ctx) == c.CVVDP_OK);
    defer c.cvvdp_destroy(ctx);
    var result: c.FcvvdpResult = undefined;
    for (0..30) |i| {
        @memset(&dark, levels[(i / 3) % 2]);
        try std.testing.expect(c.cvvdp_process_frame(ctx, &ref, &dis, &result) == c.CVVDP_OK);
    }
    try std.testing.expectApproxEqAbs(expected, result.jod, 0.005);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var args = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args.deinit();
    _ = args.next();

    var ref_filename: ?[]const u8 = null;
    var dis_filename: ?[]const u8 = null;
    var display_model: c_uint = @intCast(c.CVVDP_DISPLAY_STANDARD_FHD);
    var threads: c_uint = 0;
    var verbose = false;
    var json_output = false;

    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "-v") or std.mem.eql(u8, arg, "--verbose")) {
            verbose = true;
        } else if (std.mem.eql(u8, arg, "-j") or std.mem.eql(u8, arg, "--json")) {
            json_output = true;
        } else if (std.mem.eql(u8, arg, "-m") or std.mem.eql(u8, arg, "--model")) {
            display_model = try parseDisplayModel(args.next() orelse {
                print("Error: Missing argument for --model\n", .{});
                printUsage();
                return error.InvalidArguments;
            });
        } else if (std.mem.eql(u8, arg, "-t") or std.mem.eql(u8, arg, "--threads")) {
            threads = try std.fmt.parseInt(c_uint, args.next() orelse {
                print("Error: Missing argument for --threads\n", .{});
                printUsage();
                return error.InvalidArguments;
            }, 10);
        } else if (arg.len != 0 and arg[0] != '-') {
            if (ref_filename == null) ref_filename = arg else if (dis_filename == null) dis_filename = arg else {
                print("Error: Too many input files specified\n", .{});
                return error.TooManyFiles;
            }
        } else {
            print("Error: Unknown option '{s}'\n", .{arg});
            printUsage();
            return error.UnknownOption;
        }
    }

    if (!json_output) print("\x1b[38;5;208mfcvvdp\x1b[0m by Halide Compression, LLC | {s}\n", .{c.cvvdp_version_string()});
    const ref_path = ref_filename orelse {
        print("Error: Two input image files are required\n", .{});
        printUsage();
        return error.MissingFiles;
    };
    const dis_path = dis_filename orelse {
        print("Error: Two input image files are required\n", .{});
        printUsage();
        return error.MissingFiles;
    };
    const ref_is_y4m = hasExtension(ref_path, ".y4m");
    if (ref_is_y4m != hasExtension(dis_path, ".y4m")) {
        print("Error: Both inputs must be Y4M if one is\n", .{});
        return error.MismatchedInputTypes;
    }

    if (!ref_is_y4m) {
        if (verbose and !json_output) print("Loading reference: {s}\nLoading distorted: {s}\n", .{ ref_path, dis_path });
        var ref_img: Image = undefined;
        var dis_img: Image = undefined;
        const LoadCtx = struct {
            alloc: std.mem.Allocator, io: std.Io, path: []const u8, res: anyerror!Image = undefined,
            fn run(ctx: *@This()) void { ctx.res = loadImage(ctx.alloc, ctx.io, ctx.path); }
        };
        var dis_ctx: LoadCtx = .{ .alloc = allocator, .io = io, .path = dis_path };
        const loader = if (threads != 1) std.Thread.spawn(.{}, LoadCtx.run, .{&dis_ctx}) catch null else null;
        if (loader) |t| {
            const ref_res = loadImage(allocator, io, ref_path);
            t.join();
            ref_img = ref_res catch |err| {
                if (dis_ctx.res) |*img| img.deinit(allocator) else |_| {}
                return err;
            };
            errdefer ref_img.deinit(allocator);
            dis_img = try dis_ctx.res;
        } else {
            ref_img = try loadImage(allocator, io, ref_path);
            errdefer ref_img.deinit(allocator);
            dis_img = try loadImage(allocator, io, dis_path);
        }
        defer ref_img.deinit(allocator);
        defer dis_img.deinit(allocator);

        if (ref_img.width != dis_img.width or ref_img.height != dis_img.height) {
            print("Error: Image dimensions do not match\n  Reference: {d}x{d}\n  Distorted: {d}x{d}\n", .{ ref_img.width, ref_img.height, dis_img.width, dis_img.height });
            return error.DimensionMismatch;
        }
        try validateDimensions(ref_img.width, ref_img.height);
        const ref_rgb = if (ref_img.channels != 3) try toRGB8(allocator, ref_img) else ref_img.data;
        defer if (ref_img.channels != 3) allocator.free(ref_rgb);
        const dis_rgb = if (dis_img.channels != 3) try toRGB8(allocator, dis_img) else dis_img.data;
        defer if (dis_img.channels != 3) allocator.free(dis_rgb);

        if (verbose and !json_output) print("Image size: {d}x{d}\nDisplay model: {s}\nComputing CVVDP metric...\n", .{ ref_img.width, ref_img.height, displayModelName(display_model) });
        var ref_cv = makeCvvdpImage(ref_rgb.ptr, ref_img.width, ref_img.height, ref_img.width * 3, c.CVVDP_PIXEL_FORMAT_RGB_UINT8, c.CVVDP_COLORSPACE_SRGB);
        var dis_cv = makeCvvdpImage(dis_rgb.ptr, dis_img.width, dis_img.height, dis_img.width * 3, c.CVVDP_PIXEL_FORMAT_RGB_UINT8, c.CVVDP_COLORSPACE_SRGB);
        var result: c.FcvvdpResult = undefined;
        const err = c.cvvdp_compare_images(&ref_cv, &dis_cv, display_model, threads, null, &result);
        if (err != c.CVVDP_OK) {
            print("Error: CVVDP comparison failed: {s}\n", .{c.cvvdp_error_string(err)});
            return error.CVVDPError;
        }
        printResults(result, ref_path, dis_path, ref_img.width, ref_img.height, null, verbose, json_output);
        return;
    }

    if (verbose and !json_output) print("Opening reference video: {s}\nOpening distorted video: {s}\n", .{ ref_path, dis_path });
    const ref_file = try std.Io.Dir.cwd().openFile(io, ref_path, .{});
    defer ref_file.close(io);
    var ref_dec = try imgio.Y4mDecoder.init(allocator, io, ref_file);
    defer ref_dec.deinit();
    const dis_file = try std.Io.Dir.cwd().openFile(io, dis_path, .{});
    defer dis_file.close(io);
    var dis_dec = try imgio.Y4mDecoder.init(allocator, io, dis_file);
    defer dis_dec.deinit();

    const w = ref_dec.header.width;
    const h = ref_dec.header.height;
    if (w != dis_dec.header.width or h != dis_dec.header.height) {
        print("Error: Video dimensions do not match\n  Reference: {d}x{d}\n  Distorted: {d}x{d}\n", .{ w, h, dis_dec.header.width, dis_dec.header.height });
        return error.DimensionMismatch;
    }
    if (verbose and !json_output) print("Video size: {d}x{d}\nDisplay model: {s}\n", .{ w, h, displayModelName(display_model) });

    try validateDimensions(w, h);
    if (@as(u64, ref_dec.header.fps_num) * dis_dec.header.fps_den !=
        @as(u64, dis_dec.header.fps_num) * ref_dec.header.fps_den) return error.FrameRateMismatch;
    const fps: f32 = if (ref_dec.header.fps_num != 0) @as(f32, @floatFromInt(ref_dec.header.fps_num)) / @as(f32, @floatFromInt(ref_dec.header.fps_den)) else 0.0;
    var ctx_ptr: ?*c.FcvvdpCtx = null;
    const create_err = c.cvvdp_create(@intCast(w), @intCast(h), fps, display_model, threads, null, &ctx_ptr);
    if (create_err != c.CVVDP_OK or ctx_ptr == null) {
        print("Error: CVVDP context creation failed: {s}\n", .{c.cvvdp_error_string(create_err)});
        return error.CVVDPError;
    }
    defer c.cvvdp_destroy(ctx_ptr.?);
    if (verbose and !json_output) print("Processing frames...\n", .{});

    const converter = try FastYuvRgbConverter.init(allocator, io, w, h, threads);
    defer converter.deinit();
    const ref_rgb = try allocator.alloc(f32, w * h * 3);
    defer allocator.free(ref_rgb);
    const dis_rgb = try allocator.alloc(f32, w * h * 3);
    defer allocator.free(dis_rgb);

    var frame_index: usize = 0;
    var result: c.FcvvdpResult = undefined;
    while (true) {
        var ref_opt = try ref_dec.readFrame();
        defer if (ref_opt) |*frame| frame.deinit(allocator);
        var dis_opt = try dis_dec.readFrame();
        defer if (dis_opt) |*frame| frame.deinit(allocator);
        if (ref_opt == null and dis_opt == null) break;
        if (ref_opt == null or dis_opt == null) {
            print("Error: Video frame count does not match\n", .{});
            return error.FrameCountMismatch;
        }
        try converter.convertPair(ref_opt.?, ref_rgb, dis_opt.?, dis_rgb);
        var ref_cv = makeCvvdpImage(ref_rgb.ptr, w, h, w * 3 * @sizeOf(f32), c.CVVDP_PIXEL_FORMAT_RGB_FLOAT, c.CVVDP_COLORSPACE_LINEAR);
        var dis_cv = makeCvvdpImage(dis_rgb.ptr, w, h, w * 3 * @sizeOf(f32), c.CVVDP_PIXEL_FORMAT_RGB_FLOAT, c.CVVDP_COLORSPACE_LINEAR);
        const proc_err = c.cvvdp_process_frame(ctx_ptr.?, &ref_cv, &dis_cv, &result);
        if (proc_err != c.CVVDP_OK) {
            print("Error: CVVDP frame processing failed at frame {d}: {s}\n", .{ frame_index, c.cvvdp_error_string(proc_err) });
            return error.CVVDPError;
        }
        frame_index += 1;
    }
    if (frame_index == 0) return error.EmptyY4M;
    printResults(result, ref_path, dis_path, w, h, frame_index, verbose, json_output);
}
