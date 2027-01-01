// Original C++17 NPU Hybrid Gateway component — MIT License.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qwen4::npu::json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string num_raw; // preserve exact number formatting on round-trip
    std::string str_val;
    std::vector<Value> arr_val;
    std::vector<std::pair<std::string, Value>> obj_val; // insertion-order preserving!

    static Value make_null() { return Value{}; }
    static Value make_bool(bool b) { Value v; v.type = Type::Bool; v.bool_val = b; return v; }
    static Value make_number(double n, std::string raw = {}) {
        Value v;
        v.type = Type::Number;
        v.num_val = n;
        v.num_raw = std::move(raw);
        return v;
    }
    static Value make_int(int64_t n) {
        Value v;
        v.type = Type::Number;
        v.num_val = static_cast<double>(n);
        v.num_raw = std::to_string(n);
        return v;
    }
    static Value make_string(std::string s) {
        Value v;
        v.type = Type::String;
        v.str_val = std::move(s);
        return v;
    }
    static Value make_array() { Value v; v.type = Type::Array; return v; }
    static Value make_object() { Value v; v.type = Type::Object; return v; }

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const Value* get(std::string_view key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    Value* get_mut(std::string_view key) {
        if (type != Type::Object) return nullptr;
        for (auto& kv : obj_val) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    void set(std::string key, Value val) {
        if (type != Type::Object) {
            type = Type::Object;
            obj_val.clear();
        }
        for (auto& kv : obj_val) {
            if (kv.first == key) {
                kv.second = std::move(val);
                return;
            }
        }
        obj_val.emplace_back(std::move(key), std::move(val));
    }

    std::string get_string_or(std::string_view key, std::string fallback = {}) const {
        const Value* v = get(key);
        return (v && v->is_string()) ? v->str_val : std::move(fallback);
    }

    double get_number_or(std::string_view key, double fallback = 0.0) const {
        const Value* v = get(key);
        return (v && v->is_number()) ? v->num_val : fallback;
    }

    bool get_bool_or(std::string_view key, bool fallback = false) const {
        const Value* v = get(key);
        return (v && v->is_bool()) ? v->bool_val : fallback;
    }
};

class Parser {
public:
    explicit Parser(std::string_view input) : s_(input) {}

    bool parse(Value& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing characters at pos " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    static constexpr int kMaxDepth = 128;

    void skip_ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(Value& out, int depth, std::string& err) {
        if (depth > kMaxDepth) {
            err = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "unexpected EOF";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth + 1, err);
        if (c == '[') return parse_array(out, depth + 1, err);
        if (c == '"') {
            std::string str;
            if (!parse_string(str, err)) return false;
            out = Value::make_string(std::move(str));
            return true;
        }
        if (c == 't') return parse_literal("true", Value::make_bool(true), out, err);
        if (c == 'f') return parse_literal("false", Value::make_bool(false), out, err);
        if (c == 'n') return parse_literal("null", Value::make_null(), out, err);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        err = std::string("unexpected char '") + c + "' at pos " + std::to_string(pos_);
        return false;
    }

    bool parse_literal(std::string_view lit, Value val, Value& out, std::string& err) {
        if (s_.substr(pos_, lit.size()) != lit) {
            err = "invalid literal at pos " + std::to_string(pos_);
            return false;
        }
        pos_ += lit.size();
        out = std::move(val);
        return true;
    }

    bool parse_hex4(uint32_t& code, std::string& err) {
        if (pos_ + 4 > s_.size()) {
            err = "truncated unicode escape";
            return false;
        }
        code = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            code <<= 4;
            if (c >= '0' && c <= '9') code |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') code |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') code |= static_cast<uint32_t>(c - 'A' + 10);
            else {
                err = "invalid hex digit in unicode escape";
                return false;
            }
        }
        return true;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char uc = static_cast<unsigned char>(s_[pos_++]);
            if (uc == '"') return true;
            if (uc == '\\') {
                if (pos_ >= s_.size()) {
                    err = "truncated escape";
                    return false;
                }
                const char esc = s_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp, err)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2 > s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                                err = "missing low surrogate";
                                return false;
                            }
                            pos_ += 2;
                            uint32_t low = 0;
                            if (!parse_hex4(low, err)) return false;
                            if (low < 0xDC00u || low > 0xDFFFu) {
                                err = "invalid low surrogate";
                                return false;
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            err = "unexpected low surrogate";
                            return false;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        err = "invalid escape character";
                        return false;
                }
            } else if (uc < 0x20u) {
                err = "unescaped control character in string";
                return false;
            } else {
                out.push_back(static_cast<char>(uc));
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(Value& out, std::string& err) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size()) {
            err = "invalid number";
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else if (s_[pos_] >= '1' && s_[pos_] <= '9') {
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        } else {
            err = "invalid number";
            return false;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "invalid fraction in number";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') {
                err = "invalid exponent in number";
                return false;
            }
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        std::string raw(s_.substr(start, pos_ - start));
        char* endp = nullptr;
        const double num = std::strtod(raw.c_str(), &endp);
        if (endp != raw.c_str() + raw.size() || !std::isfinite(num)) {
            err = "number out of range";
            return false;
        }
        out = Value::make_number(num, std::move(raw));
        return true;
    }

    bool parse_array(Value& out, int depth, std::string& err) {
        ++pos_; // skip '['
        out = Value::make_array();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            Value elem;
            if (!parse_value(elem, depth, err)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated array";
                return false;
            }
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            err = "expected ',' or ']' in array";
            return false;
        }
    }

    bool parse_object(Value& out, int depth, std::string& err) {
        ++pos_; // skip '{'
        out = Value::make_object();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "expected ':' after object key";
                return false;
            }
            ++pos_;
            Value val;
            if (!parse_value(val, depth, err)) return false;
            out.obj_val.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated object";
                return false;
            }
            if (s_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            err = "expected ',' or '}' in object";
            return false;
        }
    }

    std::string_view s_;
    size_t pos_ = 0;
};

inline bool parse(std::string_view input, Value& out, std::string& err) {
    Parser p(input);
    return p.parse(out, err);
}

inline void append_escaped(std::string& dst, std::string_view sv) {
    dst.push_back('"');
    for (unsigned char c : sv) {
        switch (c) {
            case '"':  dst += "\\\""; break;
            case '\\': dst += "\\\\"; break;
            case '\b': dst += "\\b"; break;
            case '\f': dst += "\\f"; break;
            case '\n': dst += "\\n"; break;
            case '\r': dst += "\\r"; break;
            case '\t': dst += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    dst += buf;
                } else {
                    dst.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    dst.push_back('"');
}

inline void dump_to(const Value& v, std::string& dst) {
    switch (v.type) {
        case Value::Type::Null:
            dst += "null";
            break;
        case Value::Type::Bool:
            dst += v.bool_val ? "true" : "false";
            break;
        case Value::Type::Number:
            if (!v.num_raw.empty()) {
                dst += v.num_raw;
            } else if (!std::isfinite(v.num_val)) {
                dst += "0";
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", v.num_val);
                dst += buf;
            }
            break;
        case Value::Type::String:
            append_escaped(dst, v.str_val);
            break;
        case Value::Type::Array:
            dst.push_back('[');
            for (size_t i = 0; i < v.arr_val.size(); ++i) {
                if (i > 0) dst.push_back(',');
                dump_to(v.arr_val[i], dst);
            }
            dst.push_back(']');
            break;
        case Value::Type::Object:
            dst.push_back('{');
            for (size_t i = 0; i < v.obj_val.size(); ++i) {
                if (i > 0) dst.push_back(',');
                append_escaped(dst, v.obj_val[i].first);
                dst.push_back(':');
                dump_to(v.obj_val[i].second, dst);
            }
            dst.push_back('}');
            break;
    }
}

inline std::string dump(const Value& v) {
    std::string out;
    out.reserve(256);
    dump_to(v, out);
    return out;
}

} // namespace qwen4::npu::json
