// tensor.hpp — typed view over Buffer + DLPack
#pragma once
#include "buffer.hpp"
#include <dlpack/dlpack.h>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>

template<typename Row>
struct RowTraits {
    static constexpr int dlpack_cols = sizeof(Row) / sizeof(double);
    static constexpr int dlpack_stride_col = static_cast<int>(sizeof(double));
};

template<typename Row>
class TypedTensor {
public:
    explicit TypedTensor(size_t initial_capacity = 0)
        : buffer_(sizeof(Row), initial_capacity), writable_(true), dl_managed_(nullptr) {
        setup_dltensor();
    }

    TypedTensor(const TypedTensor& other)
        : buffer_(other.buffer_), writable_(other.writable_), dl_managed_(nullptr) {
        setup_dltensor();
        shape_[0] = static_cast<int64_t>(buffer_.size());
        dl_tensor_.data = buffer_.data();
    }

    TypedTensor(TypedTensor&& other) noexcept
        : buffer_(std::move(other.buffer_)), writable_(other.writable_),
          dl_managed_(other.dl_managed_) {
        other.dl_managed_ = nullptr;
        setup_dltensor();
        shape_[0] = static_cast<int64_t>(buffer_.size());
        dl_tensor_.data = buffer_.data();
    }

    ~TypedTensor() { cleanup_dlpack(); }

    TypedTensor& operator=(const TypedTensor& other) {
        if (this != &other) {
            cleanup_dlpack();
            buffer_ = other.buffer_;
            writable_ = other.writable_;
            dl_managed_ = nullptr;
            setup_dltensor();
            shape_[0] = static_cast<int64_t>(buffer_.size());
            dl_tensor_.data = buffer_.data();
        }
        return *this;
    }

    TypedTensor& operator=(TypedTensor&& other) noexcept {
        if (this != &other) {
            cleanup_dlpack();
            buffer_ = std::move(other.buffer_);
            writable_ = other.writable_;
            dl_managed_ = other.dl_managed_;
            other.dl_managed_ = nullptr;
            setup_dltensor();
            shape_[0] = static_cast<int64_t>(buffer_.size());
            dl_tensor_.data = buffer_.data();
        }
        return *this;
    }

    size_t size() const { return buffer_.size(); }
    size_t capacity() const { return buffer_.capacity(); }
    bool empty() const { return buffer_.empty(); }

    Row get(size_t index) const {
        if (index >= buffer_.size()) throw std::out_of_range("TypedTensor index out of range");
        Row r;
        std::memcpy(&r, static_cast<const uint8_t*>(buffer_.data()) + index * sizeof(Row), sizeof(Row));
        return r;
    }

    void set(size_t index, const Row& row) {
        if (index >= buffer_.size()) throw std::out_of_range("TypedTensor index out of range");
        if (!writable_) throw std::runtime_error("Tensor is read-only");
        std::memcpy(static_cast<uint8_t*>(buffer_.data()) + index * sizeof(Row), &row, sizeof(Row));
    }

    Row& operator[](size_t index) {
        if (index >= buffer_.size()) throw std::out_of_range("TypedTensor index out of range");
        return *static_cast<Row*>(static_cast<void*>(static_cast<uint8_t*>(buffer_.data()) + index * sizeof(Row)));
    }

    const Row& operator[](size_t index) const {
        if (index >= buffer_.size()) throw std::out_of_range("TypedTensor index out of range");
        return *static_cast<const Row*>(static_cast<const void*>(static_cast<const uint8_t*>(buffer_.data()) + index * sizeof(Row)));
    }

    const Row* data() const { return static_cast<const Row*>(buffer_.data()); }
    Row* mutable_data() { return writable_ ? static_cast<Row*>(buffer_.data()) : nullptr; }

    void reserve(size_t capacity) { buffer_.reserve(capacity); }
    void resize(size_t size) {
        buffer_.resize(size);
        shape_[0] = static_cast<int64_t>(buffer_.size());
        dl_tensor_.data = buffer_.data();
    }
    void clear() {
        buffer_.clear();
        shape_[0] = 0;
        dl_tensor_.data = buffer_.data();
    }
    void trim_to_fit() {
        buffer_.trim_to_fit();
        dl_tensor_.data = buffer_.data();
    }

    void append(const Row& row) { buffer_.append_raw(&row); update_shape_after_append(); }
    void append_raw(const void* ptr) {
        if (ptr) { buffer_.append_raw(ptr); update_shape_after_append(); }
    }

    void extend(const TypedTensor<Row>& other) {
        buffer_.extend(other.buffer_);
        shape_[0] = static_cast<int64_t>(buffer_.size());
        dl_tensor_.data = buffer_.data();
    }

    DLManagedTensor* ToDLPack() {
        cleanup_dlpack();
        auto* holder = new DLManagedTensorHolder;
        holder->dlmt.dl_tensor = dl_tensor_;
        holder->dlmt.manager_ctx = holder;
        holder->dlmt.deleter = [](DLManagedTensor* self) {
            auto* h = static_cast<DLManagedTensorHolder*>(self->manager_ctx);
            if (h && !h->deleted) { h->deleted = true; delete h; }
        };
        dl_managed_ = &holder->dlmt;
        return dl_managed_;
    }

    void release_dlpack() { dl_managed_ = nullptr; }

    void cleanup_dlpack() {
        if (dl_managed_ != nullptr) {
            auto* h = static_cast<DLManagedTensorHolder*>(dl_managed_->manager_ctx);
            if (h && !h->deleted) { h->deleted = true; delete h; }
            dl_managed_ = nullptr;
        }
    }

    static TypedTensor<Row> FromDLPack(DLManagedTensor* tensor) {
        if (tensor == nullptr || tensor->dl_tensor.data == nullptr)
            throw std::invalid_argument("Invalid DLPack tensor");
        DLTensor& t = tensor->dl_tensor;
        if (t.ndim != 2 || t.dtype.code != kDLFloat || t.dtype.bits != 64)
            throw std::invalid_argument("DLPack tensor must be 2D float64");
        const int64_t cols = t.shape[1];
        if (cols != RowTraits<Row>::dlpack_cols)
            throw std::invalid_argument("DLPack shape[1] does not match row type");
        const size_t n = static_cast<size_t>(t.shape[0]);
        const size_t stride_bytes = static_cast<size_t>(t.strides[0]) * sizeof(double);
        if (stride_bytes < sizeof(Row))
            throw std::invalid_argument("Invalid DLPack strides for row type");
        TypedTensor<Row> out(n);
        out.resize(n);
        Row* dst = out.mutable_data();
        const char* src_base = static_cast<const char*>(t.data);
        if (stride_bytes == sizeof(Row)) {
            std::memcpy(dst, src_base, n * sizeof(Row));
        } else {
            for (size_t i = 0; i < n; ++i)
                std::memcpy(dst + i, src_base + i * stride_bytes, sizeof(Row));
        }
        return out;
    }

    Buffer& buffer() { return buffer_; }
    const Buffer& buffer() const { return buffer_; }

private:
    struct DLManagedTensorHolder {
        DLManagedTensor dlmt;
        bool deleted = false;
    };

    void setup_dltensor() {
        dl_tensor_.data = buffer_.data();
        dl_tensor_.device.device_type = kDLCPU;
        dl_tensor_.device.device_id = 0;
        dl_tensor_.ndim = 2;
        dl_tensor_.dtype.code = kDLFloat;
        dl_tensor_.dtype.bits = 64;
        dl_tensor_.dtype.lanes = 1;
        dl_tensor_.byte_offset = 0;
        shape_[0] = static_cast<int64_t>(buffer_.size());
        shape_[1] = RowTraits<Row>::dlpack_cols;
        strides_[0] = static_cast<int64_t>(sizeof(Row));
        strides_[1] = RowTraits<Row>::dlpack_stride_col;
        dl_tensor_.shape = shape_;
        dl_tensor_.strides = strides_;
    }

    void update_shape_after_append() {
        shape_[0] = static_cast<int64_t>(buffer_.size());
        dl_tensor_.data = buffer_.data();
    }

    Buffer buffer_;
    bool writable_;
    DLManagedTensor* dl_managed_;
    DLTensor dl_tensor_;
    int64_t shape_[2];
    int64_t strides_[2];
};
