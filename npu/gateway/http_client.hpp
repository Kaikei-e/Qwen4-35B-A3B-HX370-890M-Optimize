// Original C++17 NPU Hybrid Gateway component — MIT License.
#pragma once

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace qwen4::npu::http {

struct Response {
    int status = 0;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    std::string error;

    bool ok() const { return error.empty() && status > 0; }

    std::string get_header(std::string_view name) const {
        for (const auto& kv : headers) {
            if (kv.first.size() != name.size()) continue;
            bool match = true;
            for (size_t i = 0; i < name.size(); ++i) {
                char a = kv.first[i];
                char b = name[i];
                if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
                if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
                if (a != b) { match = false; break; }
            }
            if (match) return kv.second;
        }
        return {};
    }
};

inline std::string to_lower(std::string_view sv) {
    std::string out(sv);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

inline std::string trim(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

inline int remaining_ms(std::chrono::steady_clock::time_point deadline) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    return ms > 0 ? static_cast<int>(ms) : 1;
}

inline int connect_with_timeout(const std::string& host, int port,
                                std::chrono::steady_clock::time_point deadline,
                                std::string& err) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port_str = std::to_string(port);
    struct addrinfo* res = nullptr;
    const int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0) {
        err = std::string("getaddrinfo: ") + ::gai_strerror(gai);
        return -1;
    }

    int fd = -1;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        const int rem = remaining_ms(deadline);
        if (rem <= 0) {
            err = "connect timeout";
            break;
        }
        fd = ::socket(rp->ai_family, rp->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC, rp->ai_protocol);
        if (fd < 0) continue;

        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        const int rc = ::connect(fd, rp->ai_addr, rp->ai_addrlen);
        if (rc == 0) break;
        if (errno != EINPROGRESS) {
            err = std::strerror(errno);
            ::close(fd);
            fd = -1;
            continue;
        }

        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        const int prc = ::poll(&pfd, 1, rem);
        if (prc <= 0) {
            err = (prc == 0) ? "connect timeout" : std::strerror(errno);
            ::close(fd);
            fd = -1;
            continue;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) < 0 || so_err != 0) {
            err = (so_err != 0) ? std::strerror(so_err) : std::strerror(errno);
            ::close(fd);
            fd = -1;
            continue;
        }
        break;
    }
    ::freeaddrinfo(res);
    return fd;
}

inline bool write_all(int fd, const char* data, size_t len,
                      std::chrono::steady_clock::time_point deadline,
                      std::string& err) {
    size_t sent = 0;
    while (sent < len) {
        const int rem = remaining_ms(deadline);
        if (rem <= 0) { err = "write timeout"; return false; }
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        const int prc = ::poll(&pfd, 1, rem);
        if (prc <= 0) {
            if (prc < 0 && errno == EINTR) continue;
            err = (prc == 0) ? "write timeout" : std::strerror(errno);
            return false;
        }
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            err = std::strerror(errno);
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline ssize_t read_some(int fd, char* buf, size_t cap,
                         std::chrono::steady_clock::time_point deadline,
                         std::string& err) {
    while (true) {
        const int rem = remaining_ms(deadline);
        if (rem <= 0) { err = "read timeout"; return -1; }
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, rem);
        if (prc <= 0) {
            if (prc < 0 && errno == EINTR) continue;
            err = (prc == 0) ? "read timeout" : std::strerror(errno);
            return -1;
        }
        const ssize_t n = ::recv(fd, buf, cap, 0);
        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            err = std::strerror(errno);
            return -1;
        }
        return n;
    }
}

inline bool read_until(int fd, std::string& buf, std::string_view marker,
                       size_t max_bytes,
                       std::chrono::steady_clock::time_point deadline,
                       std::string& err) {
    char tmp[4096];
    while (buf.find(marker) == std::string::npos) {
        if (buf.size() >= max_bytes) {
            err = "HTTP header exceeded limit";
            return false;
        }
        const ssize_t n = read_some(fd, tmp, sizeof(tmp), deadline, err);
        if (n <= 0) {
            if (n == 0) err = "unexpected EOF";
            return false;
        }
        buf.append(tmp, static_cast<size_t>(n));
    }
    return true;
}

inline bool read_exact(int fd, std::string& buf, size_t target_len,
                       std::chrono::steady_clock::time_point deadline,
                       std::string& err) {
    char tmp[8192];
    while (buf.size() < target_len) {
        const size_t want = std::min(sizeof(tmp), target_len - buf.size());
        const ssize_t n = read_some(fd, tmp, want, deadline, err);
        if (n <= 0) {
            if (n == 0) err = "unexpected EOF in body";
            return false;
        }
        buf.append(tmp, static_cast<size_t>(n));
    }
    return true;
}

inline bool read_chunked_body(int fd, std::string& raw_buf, std::string& out_body,
                              size_t max_bytes,
                              std::chrono::steady_clock::time_point deadline,
                              std::string& err) {
    out_body.clear();
    while (true) {
        if (!read_until(fd, raw_buf, "\r\n", max_bytes, deadline, err)) return false;
        const size_t eol = raw_buf.find("\r\n");
        std::string size_line = raw_buf.substr(0, eol);
        raw_buf.erase(0, eol + 2);
        const size_t semi = size_line.find(';');
        if (semi != std::string::npos) size_line.resize(semi);
        size_line = trim(size_line);
        size_t chunk_len = 0;
        try {
            size_t idx = 0;
            chunk_len = std::stoull(size_line, &idx, 16);
            if (idx != size_line.size()) throw std::invalid_argument("bad hex");
        } catch (...) {
            err = "invalid chunk size";
            return false;
        }
        if (chunk_len == 0) {
            // Drain optional trailer headers and terminating empty CRLF line.
            // Loop line-by-line so split packets ("0\r\n" then "\r\n") never hang!
            while (true) {
                if (!read_until(fd, raw_buf, "\r\n", max_bytes, deadline, err)) return false;
                const size_t teol = raw_buf.find("\r\n");
                raw_buf.erase(0, teol + 2);
                if (teol == 0) return true;
            }
        }
        if (out_body.size() + chunk_len > max_bytes) {
            err = "chunked response exceeded limit";
            return false;
        }
        if (!read_exact(fd, raw_buf, chunk_len + 2, deadline, err)) return false;
        out_body.append(raw_buf.data(), chunk_len);
        raw_buf.erase(0, chunk_len + 2);
    }
}

inline Response post_json(const std::string& host, int port,
                          const std::string& path,
                          const std::string& body,
                          int timeout_ms,
                          size_t max_body_bytes = 8u * 1024u * 1024u) {
    Response resp;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    const int fd = connect_with_timeout(host, port, deadline, resp.error);
    if (fd < 0) return resp;

    std::string req;
    req.reserve(body.size() + 256);
    req += "POST " + path + " HTTP/1.1\r\n";
    req += "Host: " + host + ":" + std::to_string(port) + "\r\n";
    req += "Content-Type: application/json\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    req += "Connection: close\r\n\r\n";
    req += body;

    if (!write_all(fd, req.data(), req.size(), deadline, resp.error)) {
        ::close(fd);
        return resp;
    }

    std::string buf;
    if (!read_until(fd, buf, "\r\n\r\n", 64u * 1024u, deadline, resp.error)) {
        ::close(fd);
        return resp;
    }
    const size_t hdr_end = buf.find("\r\n\r\n");
    std::string hdr_block = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    // Parse status line.
    const size_t line_end = hdr_block.find("\r\n");
    const std::string status_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    const size_t sp1 = status_line.find(' ');
    if (sp1 == std::string::npos) {
        resp.error = "malformed HTTP status line";
        ::close(fd);
        return resp;
    }
    resp.status = std::atoi(status_line.c_str() + sp1 + 1);

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        const size_t next = hdr_block.find("\r\n", pos);
        const std::string line = hdr_block.substr(pos, (next == std::string::npos) ? std::string::npos : next - pos);
        const size_t colon = line.find(':');
        if (colon != std::string::npos) {
            resp.headers.emplace_back(trim(line.substr(0, colon)), trim(line.substr(colon + 1)));
        }
        if (next == std::string::npos) break;
        pos = next + 2;
    }

    const std::string te = to_lower(resp.get_header("transfer-encoding"));
    const std::string cl = resp.get_header("content-length");
    if (te.find("chunked") != std::string::npos) {
        if (!read_chunked_body(fd, buf, resp.body, max_body_bytes, deadline, resp.error)) {
            ::close(fd);
            return resp;
        }
    } else if (!cl.empty()) {
        const size_t content_len = static_cast<size_t>(std::strtoull(cl.c_str(), nullptr, 10));
        if (content_len > max_body_bytes) {
            resp.error = "response exceeded max body size";
            ::close(fd);
            return resp;
        }
        if (!read_exact(fd, buf, content_len, deadline, resp.error)) {
            ::close(fd);
            return resp;
        }
        resp.body = std::move(buf);
    } else {
        char tmp[8192];
        while (true) {
            const ssize_t n = read_some(fd, tmp, sizeof(tmp), deadline, resp.error);
            if (n < 0) { ::close(fd); return resp; }
            if (n == 0) break;
            if (buf.size() + static_cast<size_t>(n) > max_body_bytes) {
                resp.error = "response exceeded max body size";
                ::close(fd);
                return resp;
            }
            buf.append(tmp, static_cast<size_t>(n));
        }
        resp.body = std::move(buf);
    }

    ::close(fd);
    return resp;
}

} // namespace qwen4::npu::http
