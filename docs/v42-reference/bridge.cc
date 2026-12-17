// SPDX-License-Identifier: GPL-3.0-or-later
// Single-frame float32 stdin -> planar RGB float32 stdout. No development pipeline.
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <fcntl.h>
#include <io.h>
#include "librtprocess.h"

int main(int argc, char **argv) {
    if (argc != 5 || std::strlen(argv[2]) != 4) return 10;
    const int w = std::atoi(argv[3]), h = std::atoi(argv[4]);
    if (w < 64 || h < 64 || w > 65536 || h > 65536 || 1LL * w * h > 268435456) return 11;
    const bool rcd = std::strcmp(argv[1], "RCD") == 0;
    if (!rcd && std::strcmp(argv[1], "AMaZE") != 0) return 12;
    unsigned cfa[2][2];
    for (int i = 0; i < 4; ++i) {
        const char c = argv[2][i];
        if (c != 'R' && c != 'G' && c != 'B') return 13;
        cfa[i / 2][i % 2] = c == 'R' ? 0 : c == 'G' ? 1 : 2;
    }
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    const size_t n = size_t(w) * h;
    std::vector<float> in(n), out(3 * n);
    if (std::fread(in.data(), sizeof(float), n, stdin) != n) return 14;
    std::vector<float *> raw(h), red(h), green(h), blue(h);
    for (int i = 0; i < h; ++i) {
        raw[i] = in.data() + i * w;
        red[i] = out.data() + i * w;
        green[i] = red[i] + n;
        blue[i] = green[i] + n;
    }
    const auto progress = [](double) { return false; };
    rpError status;
    if (rcd) {
        for (auto &x : in) x *= 65536.f;
        status = rcd_demosaic(w, h, raw.data(), red.data(), green.data(), blue.data(),
                              cfa, progress, 1, false, false);
        for (auto &x : out) x /= 65536.f;
    } else {
        status = amaze_demosaic(w, h, 0, 0, w, h, raw.data(), red.data(), green.data(),
                                blue.data(), cfa, progress, 1., 0, 1.f, 1.f);
    }
    if (status != RP_NO_ERROR) return int(status);
    return std::fwrite(out.data(), sizeof(float), out.size(), stdout) == out.size() ? 0 : 15;
}
