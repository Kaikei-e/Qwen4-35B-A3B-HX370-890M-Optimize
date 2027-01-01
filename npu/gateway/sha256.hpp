// C++17 SHA-256 implementation (FIPS 180-4) — MIT License.
#pragma once

#include <array>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>

namespace qwen4::npu {

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf_[buf_len_++] = data[i];
            if (buf_len_ == 64) {
                transform();
                bit_len_ += 512;
                buf_len_ = 0;
            }
        }
    }

    void update(std::string_view sv) {
        update(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
    }

    std::string final_hex() {
        size_t i = buf_len_;
        if (buf_len_ < 56) {
            buf_[i++] = 0x80;
            while (i < 56) buf_[i++] = 0x00;
        } else {
            buf_[i++] = 0x80;
            while (i < 64) buf_[i++] = 0x00;
            transform();
            buf_.fill(0);
        }

        bit_len_ += static_cast<uint64_t>(buf_len_) * 8u;
        for (int j = 7; j >= 0; --j) {
            buf_[56 + (7 - j)] = static_cast<uint8_t>((bit_len_ >> (j * 8)) & 0xffu);
        }
        transform();

        std::array<uint8_t, 32> digest{};
        for (size_t j = 0; j < 8; ++j) {
            digest[j * 4 + 0] = static_cast<uint8_t>((state_[j] >> 24) & 0xffu);
            digest[j * 4 + 1] = static_cast<uint8_t>((state_[j] >> 16) & 0xffu);
            digest[j * 4 + 2] = static_cast<uint8_t>((state_[j] >> 8) & 0xffu);
            digest[j * 4 + 3] = static_cast<uint8_t>((state_[j]) & 0xffu);
        }

        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint8_t b : digest) oss << std::setw(2) << static_cast<int>(b);
        return oss.str();
    }

    static std::string hex(std::string_view sv) {
        Sha256 h;
        h.update(sv);
        return h.final_hex();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform() {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        std::array<uint32_t, 64> w{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(buf_[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(buf_[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(buf_[i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(buf_[i * 4 + 3]));
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }

        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t bit_len_ = 0;
    size_t buf_len_ = 0;
};

} // namespace qwen4::npu
