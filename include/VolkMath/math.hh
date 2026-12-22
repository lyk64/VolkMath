#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <type_traits>
#include <utility>

namespace volk::math {

template <class V, class T>
concept vec2_like = requires(const V& v) {
    { v.x } -> std::convertible_to<T>;
    { v.y } -> std::convertible_to<T>;
};

template <std::floating_point T>
struct Vec2 {
    T x{};
    T y{};

    constexpr Vec2() noexcept = default;
    constexpr Vec2(T x_, T y_) noexcept : x(x_), y(y_) {}

    template <vec2_like<T> V>
        requires (!requires(const V& v) { v.z; })
    constexpr explicit(!std::is_same_v<std::remove_cvref_t<decltype(std::declval<const V&>().x)>, T>)
    Vec2(const V& v) noexcept : x(static_cast<T>(v.x)), y(static_cast<T>(v.y)) {}

    [[nodiscard]] constexpr bool operator==(const Vec2&) const noexcept = default;

    [[nodiscard]] constexpr Vec2 operator-() const noexcept { return { -x, -y }; }

    [[nodiscard]] constexpr Vec2 operator+(const Vec2& other) const noexcept { return { x + other.x, y + other.y }; }
    constexpr Vec2& operator+=(const Vec2& other) noexcept { x += other.x; y += other.y; return *this; }

    [[nodiscard]] constexpr Vec2 operator-(const Vec2& other) const noexcept { return { x - other.x, y - other.y }; }
    constexpr Vec2& operator-=(const Vec2& other) noexcept { x -= other.x; y -= other.y; return *this; }

    [[nodiscard]] constexpr Vec2 operator*(T scalar) const noexcept { return { x * scalar, y * scalar }; }
    constexpr Vec2& operator*=(T scalar) noexcept { x *= scalar; y *= scalar; return *this; }

    [[nodiscard]] constexpr Vec2 operator/(T scalar) const noexcept { return { x / scalar, y / scalar }; }
    constexpr Vec2& operator/=(T scalar) noexcept { x /= scalar; y /= scalar; return *this; }

    [[nodiscard]] T& operator[](std::size_t i) { assert(i < 2); return *(&x + i); }
    [[nodiscard]] const T& operator[](std::size_t i) const { assert(i < 2); return *(&x + i); }

    [[nodiscard]] constexpr T length_squared() const noexcept { return x * x + y * y; }
    [[nodiscard]] T length() const noexcept { return std::sqrt(length_squared()); }
    [[nodiscard]] T distance(const Vec2& o) const noexcept { return (*this - o).length(); }

    [[nodiscard]] constexpr bool is_zero() const noexcept { return *this == Vec2{}; }

    [[nodiscard]] bool is_nan() const noexcept { return std::isnan(x) || std::isnan(y); }
};

template <std::floating_point T>
struct Vec3 {
    T x{};
    T y{};
    T z{};

    constexpr Vec3() noexcept = default;
    constexpr Vec3(T x_, T y_, T z_) noexcept : x(x_), y(y_), z(z_) {}

    [[nodiscard]] constexpr bool operator==(const Vec3&) const noexcept = default;

    [[nodiscard]] constexpr Vec3 operator-() const noexcept { return { -x, -y, -z }; }

    [[nodiscard]] constexpr Vec3 operator+(const Vec3& other) const noexcept { return { x + other.x, y + other.y, z + other.z }; }
    constexpr Vec3& operator+=(const Vec3& other) noexcept { x += other.x; y += other.y; z += other.z; return *this; }

    [[nodiscard]] constexpr Vec3 operator-(const Vec3& other) const noexcept { return { x - other.x, y - other.y, z - other.z }; }
    constexpr Vec3& operator-=(const Vec3& other) noexcept { x -= other.x; y -= other.y; z -= other.z; return *this; }

    [[nodiscard]] constexpr Vec3 operator*(const Vec3& other) const noexcept { return { x * other.x, y * other.y, z * other.z }; }
    constexpr Vec3& operator*=(const Vec3& other) noexcept { x *= other.x; y *= other.y; z *= other.z; return *this; }

    [[nodiscard]] constexpr Vec3 operator*(T scalar) const noexcept { return { x * scalar, y * scalar, z * scalar }; }
    constexpr Vec3& operator*=(T scalar) noexcept { x *= scalar; y *= scalar; z *= scalar; return *this; }

    [[nodiscard]] constexpr Vec3 operator/(T scalar) const noexcept { return { x / scalar, y / scalar, z / scalar }; }
    constexpr Vec3& operator/=(T scalar) noexcept { x /= scalar; y /= scalar; z /= scalar; return *this; }

    [[nodiscard]] T& operator[](std::size_t i) { assert(i < 3); return *(&x + i); }
    [[nodiscard]] const T& operator[](std::size_t i) const { assert(i < 3); return *(&x + i); }

    [[nodiscard]] constexpr T length_squared() const noexcept { return x * x + y * y + z * z; }
    [[nodiscard]] T length() const noexcept { return std::sqrt(length_squared()); }
    [[nodiscard]] T distance(const Vec3& other) const noexcept { return (*this - other).length(); }

    [[nodiscard]] constexpr bool is_zero() const noexcept { return *this == Vec3{}; }

    [[nodiscard]] bool is_nan() const noexcept { return std::isnan(x) || std::isnan(y) || std::isnan(z); }

    static constexpr T dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
    constexpr T dot(const Vec3& o) const noexcept { return dot(*this, o); }

    static constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
    constexpr Vec3 cross(const Vec3& o) const noexcept { return cross(*this, o); }

    [[nodiscard]] Vec3 normalize() const noexcept {
        const T len = length();
        if (len > T(0)) return *this / len;
        return { T(0), T(0), T(0) };
    }
};

template <std::floating_point T>
struct Vec4 {
    T x{};
    T y{};
    T z{};
    T w{};

    constexpr Vec4() noexcept = default;
    constexpr Vec4(T x_, T y_, T z_, T w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}

    [[nodiscard]] constexpr bool operator==(const Vec4&) const noexcept = default;

    [[nodiscard]] constexpr Vec4 operator-() const noexcept { return { -x, -y, -z, -w }; }

    [[nodiscard]] constexpr Vec4 operator+(const Vec4& o) const noexcept { return { x + o.x, y + o.y, z + o.z, w + o.w }; }
    constexpr Vec4& operator+=(const Vec4& o) noexcept { x += o.x; y += o.y; z += o.z; w += o.w; return *this; }

    [[nodiscard]] constexpr Vec4 operator-(const Vec4& o) const noexcept { return { x - o.x, y - o.y, z - o.z, w - o.w }; }
    constexpr Vec4& operator-=(const Vec4& o) noexcept { x -= o.x; y -= o.y; z -= o.z; w -= o.w; return *this; }

    [[nodiscard]] constexpr Vec4 operator*(T scalar) const noexcept { return { x * scalar, y * scalar, z * scalar, w * scalar }; }
    constexpr Vec4& operator*=(T scalar) noexcept { x *= scalar; y *= scalar; z *= scalar; w *= scalar; return *this; }

    [[nodiscard]] constexpr Vec4 operator/(T scalar) const noexcept { return { x / scalar, y / scalar, z / scalar, w / scalar }; }
    constexpr Vec4& operator/=(T scalar) noexcept { x /= scalar; y /= scalar; z /= scalar; w /= scalar; return *this; }

    [[nodiscard]] T& operator[](std::size_t i) { assert(i < 4); return *(&x + i); }
    [[nodiscard]] const T& operator[](std::size_t i) const { assert(i < 4); return *(&x + i); }

    [[nodiscard]] constexpr T length_squared() const noexcept { return x * x + y * y + z * z + w * w; }
    [[nodiscard]] T length() const noexcept { return std::sqrt(length_squared()); }

    [[nodiscard]] constexpr bool is_zero() const noexcept { return *this == Vec4{}; }

    [[nodiscard]] bool is_nan() const noexcept { return std::isnan(x) || std::isnan(y) || std::isnan(z) || std::isnan(w); }

    static constexpr T dot(const Vec4& a, const Vec4& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
    constexpr T dot(const Vec4& o) const noexcept { return dot(*this, o); }

    [[nodiscard]] constexpr Vec4 operator*(const Vec4& b) const noexcept {
        return {
            w * b.x + x * b.w + y * b.z - z * b.y,
            w * b.y - x * b.z + y * b.w + z * b.x,
            w * b.z + x * b.y - y * b.x + z * b.w,
            w * b.w - x * b.x - y * b.y - z * b.z
        };
    }

    [[nodiscard]] constexpr Vec4 conjugate() const noexcept {
        return { -x, -y, -z,  w };
    }

    [[nodiscard]] constexpr Vec3<T> rotate(const Vec3<T>& v) const noexcept {
        const Vec3<T> u{ x,y,z };
        const T s = w;
        const Vec3<T> t = u.cross(v) * T(2);
        return v + t * s + u.cross(t);
    }

    [[nodiscard]] constexpr Vec3<T> rotate_inv(const Vec3<T>& v) const noexcept {
        const Vec3<T> u{ x,y,z };
        const T s = w;
        const Vec3<T> t = u.cross(v) * T(2);
        return v - t * s + u.cross(t);
    }
};

template <std::floating_point T>
struct Mat3x3 {
    Vec3<T> column0{};
    Vec3<T> column1{};
    Vec3<T> column2{};

    constexpr Mat3x3(const Vec3<T>& c0, const Vec3<T>& c1, const Vec3<T>& c2) noexcept : column0(c0), column1(c1), column2(c2) {}

    constexpr Mat3x3(const Vec4<T>& q) noexcept {
        const T x = q.x, y = q.y, z = q.z, w = q.w;
        const T x2 = x + x, y2 = y + y, z2 = z + z;

        const T xx = x2 * x, yy = y2 * y, zz = z2 * z;
        const T xy = x2 * y, xz = x2 * z, xw = x2 * w;
        const T yz = y2 * z, yw = y2 * w, zw = z2 * w;

        column0 = { T(1) - yy - zz, xy + zw, xz - yw };
        column1 = { xy - zw, T(1) - xx - zz, yz + xw };
        column2 = { xz + yw, yz - xw, T(1) - xx - yy };
    }

    [[nodiscard]] constexpr Mat3x3 get_transpose() const noexcept {
        return {
            { column0.x, column1.x, column2.x },
            { column0.y, column1.y, column2.y },
            { column0.z, column1.z, column2.z }
        };
    }

    [[nodiscard]] constexpr Vec3<T> transform(const Vec3<T>& other) const noexcept {
        return column0 * other.x + column1 * other.y + column2 * other.z;
    }

    [[nodiscard]] constexpr Mat3x3 operator*(const Mat3x3& rhs) const noexcept {
        return { transform(rhs.column0), transform(rhs.column1), transform(rhs.column2) };
    }
};

template <std::floating_point T>
struct Mat3x4 {
    Vec4<T> row0{};
    Vec4<T> row1{};
    Vec4<T> row2{};

    [[nodiscard]] constexpr Vec3<T> x_axis() const noexcept { return { row0.x, row1.x, row2.x }; }
    [[nodiscard]] constexpr Vec3<T> y_axis() const noexcept { return { row0.y, row1.y, row2.y }; }
    [[nodiscard]] constexpr Vec3<T> z_axis() const noexcept { return { row0.z, row1.z, row2.z }; }
    [[nodiscard]] constexpr Vec3<T> origin() const noexcept { return { row0.w, row1.w, row2.w }; }

    [[nodiscard]] constexpr Vec3<T> transform_point(const Vec3<T>& p) const noexcept {
        return x_axis() * p.x + y_axis() * p.y + z_axis() * p.z + origin();
    }
};

template <std::floating_point T>
struct Mat4x4 {
    Vec4<T> column0{};
    Vec4<T> column1{};
    Vec4<T> column2{};
    Vec4<T> column3{};

    [[nodiscard]] constexpr Vec4<T> transform_point(const Vec3<T>& p) const noexcept {
        return column0 * p.x + column1 * p.y + column2 * p.z + column3;
    }
};

template <std::floating_point T>
struct OrientedScale {
    Vec3<T> scale{ T(1), T(1), T(1) };
    Vec4<T> rotation{};

    [[nodiscard]] constexpr Mat3x3<T> to_mat3x3() const noexcept {
        const Mat3x3<T> rot{ rotation };
        Mat3x3<T> transpose = rot.get_transpose();
        transpose.column0 *= scale.x;
        transpose.column1 *= scale.y;
        transpose.column2 *= scale.z;
        return transpose * rot;
    }
};

template <std::floating_point T>
struct Transform {
    Vec4<T> m_rotation{};
    Vec3<T> m_position{};

    [[nodiscard]] constexpr Vec3<T> transform_point(const Vec3<T>& point) const noexcept {
        return m_rotation.rotate(point) + m_position;
    }
};

using Vec2f = Vec2<float>;
using Vec3f = Vec3<float>;
using Vec4f = Vec4<float>;
using Vec2d = Vec2<double>;
using Vec3d = Vec3<double>;
using Vec4d = Vec4<double>;
using Mat3x3f = Mat3x3<float>;
using Mat3x4f = Mat3x4<float>;
using Mat4x4f = Mat4x4<float>;

namespace geometry {

template <std::floating_point T>
struct Triangle {
    Vec3<T> v0{};
    Vec3<T> v1{};
    Vec3<T> v2{};

    [[nodiscard]] constexpr Vec3<T> center() const noexcept {
        return (v0 + v1 + v2) / T{ 3 };
    }
};

template <std::floating_point T>
struct Bounds2D {
    Vec2<T> min{ std::numeric_limits<T>::infinity(), std::numeric_limits<T>::infinity() };
    Vec2<T> max{ -std::numeric_limits<T>::infinity(), -std::numeric_limits<T>::infinity() };

    constexpr void expand(const Vec2<T>& p) noexcept {
        min.x = (std::min)(min.x, p.x); max.x = (std::max)(max.x, p.x);
        min.y = (std::min)(min.y, p.y); max.y = (std::max)(max.y, p.y);
    }
};

template <std::floating_point T>
struct AABB {
    Vec3<T> min{ std::numeric_limits<T>::infinity(), std::numeric_limits<T>::infinity(), std::numeric_limits<T>::infinity() };
    Vec3<T> max{ -std::numeric_limits<T>::infinity(), -std::numeric_limits<T>::infinity(), -std::numeric_limits<T>::infinity() };

    [[nodiscard]] constexpr Vec3<T> extent() const noexcept { return max - min; }

    [[nodiscard]] constexpr AABB padded(T amount) const noexcept {
        const Vec3<T> padding{ amount, amount, amount };
        return { min - padding, max + padding };
    }

    [[nodiscard]] constexpr std::array<Vec3<T>, 8> corners() const noexcept {
        return { {
            { min.x, min.y, min.z }, { max.x, min.y, min.z }, { min.x, max.y, min.z }, { max.x, max.y, min.z },
            { min.x, min.y, max.z }, { max.x, min.y, max.z }, { min.x, max.y, max.z }, { max.x, max.y, max.z },
        } };
    }

    constexpr void expand(const Vec3<T>& p) noexcept {
        min.x = (std::min)(min.x, p.x); max.x = (std::max)(max.x, p.x);
        min.y = (std::min)(min.y, p.y); max.y = (std::max)(max.y, p.y);
        min.z = (std::min)(min.z, p.z); max.z = (std::max)(max.z, p.z);
    }

    [[nodiscard]] bool intersects(const Vec3<T>& origin, const Vec3<T>& dir, T& tmin, T& tmax) const noexcept {
        tmin = T(0);
        tmax = (std::numeric_limits<T>::max)();

        for (int i = 0; i < 3; ++i) {
            const T invD = T(1) / (&dir.x)[i];
            T t0 = ((&min.x)[i] - (&origin.x)[i]) * invD;
            T t1 = ((&max.x)[i] - (&origin.x)[i]) * invD;
            if (invD < T(0)) std::swap(t0, t1);

            tmin = t0 > tmin ? t0 : tmin;
            tmax = t1 < tmax ? t1 : tmax;
            if (tmax <= tmin) return false;
        }
        return true;
    }

    [[nodiscard]] constexpr int longest_axis() const noexcept {
        const auto e = extent();
        const std::array<T, 3> a{ e.x, e.y, e.z };
        const auto it = std::max_element(a.begin(), a.end());
        return static_cast<int>(it - a.begin());
    }
};

} // namespace geometry

namespace angle {

template <class T>
[[nodiscard]] constexpr T rad_to_deg(T r) noexcept {
    return r * (T{ 180 } / std::numbers::pi_v<T>);
}

template <class T>
[[nodiscard]] constexpr T deg_to_rad(T d) noexcept {
    return d * (std::numbers::pi_v<T> / T{ 180 });
}

template <std::floating_point T>
[[nodiscard]] constexpr T wrap_deg180(T d) noexcept {
    return std::remainder(d, T{ 360 });
}

template <std::floating_point T>
[[nodiscard]] Vec3<T> quat_to_euler_angles_deg(const Vec4<T>& q) noexcept {
    const T len2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (len2 <= std::numeric_limits<T>::epsilon()) return { T{0}, T{0}, T{0} };

    const T invLen = T{ 1 } / std::sqrt(len2);
    const T x = q.x * invLen, y = q.y * invLen, z = q.z * invLen, w = q.w * invLen;

    const T sinp = T{ 2 } *(w * x - y * z);
    const T pitch = (std::fabs(sinp) >= T{ 1 })
        ? std::copysign(std::numbers::pi_v<T> *T{ 0.5 }, sinp)
        : std::asin(sinp);

    const T siny_cosp = T{ 2 } *(w * y + z * x);
    const T cosy_cosp = T{ 1 } - T{ 2 } *(x * x + y * y);
    const T yaw = std::atan2(siny_cosp, cosy_cosp);

    const T sinr_cosp = T{ 2 } *(w * z + x * y);
    const T cosr_cosp = T{ 1 } - T{ 2 } *(y * y + z * z);
    const T roll = std::atan2(sinr_cosp, cosr_cosp);

    return {
        wrap_deg180(rad_to_deg(pitch)),
        wrap_deg180(rad_to_deg(yaw)),
        wrap_deg180(rad_to_deg(roll))
    };
}

template <std::floating_point T>
inline Vec2<T> calculate_angles(const Vec3<T>& src, const Vec3<T>& dst) noexcept {
    Vec3<T> dir = src - dst;
    const T len = dir.length();
    if (len == T{}) return { T{}, T{} };

    const T pitch = std::asin(dir.y / len);
    const T yaw = -std::atan2(dir.x, -dir.z);

    return { rad_to_deg(pitch), rad_to_deg(yaw) };
}

template <std::floating_point T>
constexpr Vec2<T>& normalize_angles(Vec2<T>& vector) noexcept {
    vector.x = std::clamp(vector.x, T{ -89 }, T{ 89 });

    while (vector.y > T{ 180 }) vector.y -= T{ 360 };
    while (vector.y <= T{ -180 }) vector.y += T{ 360 };

    return vector;
}

} // namespace angle

namespace projection {

template <std::floating_point T>
[[nodiscard]] Mat4x4<T> view_projection(const Vec3<T>& origin, const Vec3<T>& forward, const Vec3<T>& right, const Vec3<T>& up, std::type_identity_t<T> horizontal_fov_deg, std::type_identity_t<T> aspect_ratio) noexcept {
    const T scale = T{ 1 } / std::tan(angle::deg_to_rad(horizontal_fov_deg * T{ 0.5 }));
    const Vec3<T> scaled_right = right * scale;
    const Vec3<T> scaled_up = up * (scale * aspect_ratio);

    return {
        { scaled_right.x, scaled_up.x, T{ 0 }, forward.x },
        { scaled_right.y, scaled_up.y, T{ 0 }, forward.y },
        { scaled_right.z, scaled_up.z, T{ 0 }, forward.z },
        { -scaled_right.dot(origin), -scaled_up.dot(origin), T{ 0 }, -forward.dot(origin) },
    };
}

template <std::floating_point T, vec2_like<T> Viewport>
[[nodiscard]] constexpr std::optional<Vec2<T>> world_to_screen(const Mat4x4<T>& view_projection, const Vec3<T>& world, const Viewport& viewport, std::type_identity_t<T> min_w = T{ 0.001 }) noexcept {
    const Vec4<T> clip = view_projection.transform_point(world);
    if (!(clip.w >= min_w)) return std::nullopt;

    const Vec2<T> half{ static_cast<T>(viewport.x) * T{ 0.5 }, static_cast<T>(viewport.y) * T{ 0.5 } };
    return Vec2<T>{ half.x + half.x * clip.x / clip.w, half.y - half.y * clip.y / clip.w };
}

template <std::floating_point T>
using BoxCorners = std::array<Vec2<T>, 8>;

template <std::floating_point T, std::invocable<const Vec3<T>&> Project>
    requires std::same_as<std::invoke_result_t<Project&, const Vec3<T>&>, std::optional<Vec2<T>>>
[[nodiscard]] constexpr std::optional<BoxCorners<T>> project_corners(const std::array<Vec3<T>, 8>& corners, Project project) {
    BoxCorners<T> screen;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const auto corner = project(corners[i]);
        if (!corner) return std::nullopt;
        screen[i] = *corner;
    }
    return screen;
}

template <std::floating_point T, vec2_like<T> Viewport>
[[nodiscard]] constexpr bool in_viewport(const Vec2<T>& point, const Viewport& viewport) noexcept {
    return point.x >= T{ 0 } && point.y >= T{ 0 } && point.x <= static_cast<T>(viewport.x) && point.y <= static_cast<T>(viewport.y);
}

template <std::floating_point T>
[[nodiscard]] T bearing(const Mat4x4<T>& view_projection, const Vec3<T>& eye, const Vec3<T>& world) noexcept {
    const Vec3<T> right{ view_projection.column0.x, T{ 0 }, view_projection.column2.x };
    const Vec3<T> forward{ -right.z, T{ 0 }, right.x };
    const Vec3<T> offset = world - eye;
    return std::atan2(offset.dot(right), offset.dot(forward));
}

} // namespace projection

} // namespace volk::math
