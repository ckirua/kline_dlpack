// buffer.hpp — generic row storage (no row type; raw bytes)
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <stdexcept>

class Buffer {
public:
    explicit Buffer(size_t row_stride, size_t initial_capacity = 0)
        : row_stride_(row_stride), data_() {
        if (row_stride == 0) throw std::invalid_argument("Buffer: row_stride must be > 0");
        data_.reserve(row_stride * initial_capacity);
    }

    Buffer(const Buffer& other) : row_stride_(other.row_stride_), data_(other.data_) {}
    Buffer(Buffer&& other) noexcept
        : row_stride_(other.row_stride_), data_(std::move(other.data_)) {}

    Buffer& operator=(const Buffer& other) {
        if (this != &other) {
            if (row_stride_ != other.row_stride_)
                throw std::invalid_argument("Buffer: row_stride mismatch on assign");
            data_ = other.data_;
        }
        return *this;
    }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            row_stride_ = other.row_stride_;
            data_ = std::move(other.data_);
        }
        return *this;
    }

    size_t row_stride() const { return row_stride_; }
    size_t size() const { return row_stride_ ? (data_.size() / row_stride_) : 0; }
    size_t capacity() const { return row_stride_ ? (data_.capacity() / row_stride_) : 0; }
    bool empty() const { return data_.empty(); }

    void* data() { return data_.data(); }
    const void* data() const { return data_.data(); }

    void reserve(size_t num_rows) { data_.reserve(row_stride_ * num_rows); }
    void resize(size_t num_rows) { data_.resize(row_stride_ * num_rows); }

    void append_raw(const void* row) {
        if (row == nullptr) return;
        const size_t old_size = data_.size();
        data_.resize(old_size + row_stride_);
        std::memcpy(data_.data() + old_size, row, row_stride_);
    }

    void extend(const Buffer& other) {
        if (other.row_stride_ != row_stride_)
            throw std::invalid_argument("Buffer::extend: row_stride mismatch");
        const size_t n = other.data_.size();
        if (n == 0) return;
        const size_t old_size = data_.size();
        data_.resize(old_size + n);
        std::memcpy(data_.data() + old_size, other.data_.data(), n);
    }

    void clear() { data_.clear(); }
    void trim_to_fit() { data_.shrink_to_fit(); }

private:
    size_t row_stride_;
    std::vector<uint8_t> data_;
};
