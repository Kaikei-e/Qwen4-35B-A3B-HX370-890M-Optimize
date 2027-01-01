// SHA-256 implemented from the algorithm description in NIST FIPS 180-4 — MIT License.
// Used only for cache keys and file names. Section numbers below refer to FIPS 180-4.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace qwen4::npu {

class Sha256 {
public:
    // One-shot digest of msg as 64 lowercase hex digits.
    static std::string hex(std::string_view msg) {
        State h = kInitial;
        const size_t whole = msg.size() - msg.size() % kBlock;
        for (size_t at = 0; at < whole; at += kBlock) compress(h, msg.substr(at, kBlock));

        // 5.1.1: leftover bytes, a 1 bit, zeros, then the 64-bit message length.
        // The zero-filled tail is one block, or two when the 9 extra bytes do not fit.
        const std::string_view rest = msg.substr(whole);
        std::string tail(rest.size() + 9 <= kBlock ? kBlock : 2 * kBlock, '\0');
        std::copy(rest.begin(), rest.end(), tail.begin());
        tail[rest.size()] = static_cast<char>(0x80);
        uint64_t bits = static_cast<uint64_t>(msg.size()) * 8;
        for (auto out = tail.rbegin(); bits != 0; ++out, bits >>= 8) *out = static_cast<char>(bits & 0xff);
        for (size_t at = 0; at < tail.size(); at += kBlock) compress(h, std::string_view(tail).substr(at, kBlock));

        std::string digest;
        digest.reserve(64);
        for (const uint32_t word : h) {
            for (int shift = 28; shift >= 0; shift -= 4) digest.push_back("0123456789abcdef"[(word >> shift) & 0xf]);
        }
        return digest;
    }

private:
    using State = std::array<uint32_t, 8>;
    static constexpr size_t kBlock = 64;

    // 5.3.3: initial hash value.
    static constexpr State kInitial = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };

    // 4.2.2: round constants.
    static constexpr std::array<uint32_t, 64> kRound = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static constexpr uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

    // 6.2.2, keeping only the last 16 schedule words in a circular buffer.
    static void compress(State& h, std::string_view block) {
        std::array<uint32_t, 16> w{};
        for (size_t i = 0; i < kBlock; ++i) w[i / 4] = (w[i / 4] << 8) | static_cast<unsigned char>(block[i]);

        State v = h; // a..h are v[0]..v[7]
        for (size_t t = 0; t < kRound.size(); ++t) {
            uint32_t& wt = w[t % 16];
            if (t >= 16) {
                const uint32_t w2 = w[(t - 2) % 16];
                const uint32_t w15 = w[(t - 15) % 16];
                wt += (rotr(w2, 17) ^ rotr(w2, 19) ^ (w2 >> 10)) + w[(t - 7) % 16] +
                      (rotr(w15, 7) ^ rotr(w15, 18) ^ (w15 >> 3));
            }
            const uint32_t t1 = v[7] + (rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25)) +
                                ((v[4] & v[5]) ^ (~v[4] & v[6])) + kRound[t] + wt;
            const uint32_t t2 = (rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22)) +
                                ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
            std::copy_backward(v.begin(), v.end() - 1, v.end());
            v[4] += t1;
            v[0] = t1 + t2;
        }
        for (size_t i = 0; i < h.size(); ++i) h[i] += v[i];
    }
};

} // namespace qwen4::npu
