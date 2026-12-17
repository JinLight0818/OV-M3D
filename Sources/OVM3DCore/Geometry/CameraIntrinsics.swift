import Foundation

public enum ImageRotation: String, Codable, CaseIterable, Sendable {
    case up
    case clockwise
    case counterClockwise
    case upsideDown

    public func rotated(size: PixelSize) -> PixelSize {
        switch self {
        case .up, .upsideDown:
            return size
        case .clockwise, .counterClockwise:
            return PixelSize(width: size.height, height: size.width)
        }
    }

    /// Maps a point in the source image to the rotated image.
    public func map(point: PixelPoint, sourceSize: PixelSize) -> PixelPoint {
        switch self {
        case .up:
            return point
        case .clockwise:
            return PixelPoint(x: Double(sourceSize.height) - point.y, y: point.x)
        case .counterClockwise:
            return PixelPoint(x: point.y, y: Double(sourceSize.width) - point.x)
        case .upsideDown:
            return PixelPoint(
                x: Double(sourceSize.width) - point.x,
                y: Double(sourceSize.height) - point.y
            )
        }
    }

    /// Maps a point in the rotated image back to the source image.
    public func unmap(point: PixelPoint, sourceSize: PixelSize) -> PixelPoint {
        switch self {
        case .up:
            return point
        case .clockwise:
            return PixelPoint(x: point.y, y: Double(sourceSize.height) - point.x)
        case .counterClockwise:
            return PixelPoint(
                x: Double(sourceSize.width) - point.y,
                y: point.x
            )
        case .upsideDown:
            return PixelPoint(
                x: Double(sourceSize.width) - point.x,
                y: Double(sourceSize.height) - point.y
            )
        }
    }
}

public struct CameraIntrinsics: Codable, Equatable, Sendable {
    public var fx: Double
    public var fy: Double
    public var cx: Double
    public var cy: Double

    public init(fx: Double, fy: Double, cx: Double, cy: Double) throws {
        guard fx.isFinite, fy.isFinite, cx.isFinite, cy.isFinite,
              fx > 0, fy > 0 else {
            throw GeometryError.invalidIntrinsics
        }
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
    }

    public func scaledForDepth(
        depthWidth: Int,
        depthHeight: Int,
        imageWidth: Int,
        imageHeight: Int
    ) throws -> CameraIntrinsics {
        guard depthWidth > 0, depthHeight > 0, imageWidth > 0, imageHeight > 0 else {
            throw GeometryError.invalidSize
        }
        let sx = Double(depthWidth) / Double(imageWidth)
        let sy = Double(depthHeight) / Double(imageHeight)
        return try CameraIntrinsics(
            fx: fx * sx,
            fy: fy * sy,
            cx: cx * sx,
            cy: cy * sy
        )
    }

    /// Rotates camera intrinsics together with the captured image.
    public func rotated(_ rotation: ImageRotation, sourceSize: PixelSize) throws -> CameraIntrinsics {
        guard sourceSize.isValid else { throw GeometryError.invalidSize }
        switch rotation {
        case .up:
            return self
        case .clockwise:
            return try CameraIntrinsics(
                fx: fy,
                fy: fx,
                cx: Double(sourceSize.height) - cy,
                cy: cx
            )
        case .counterClockwise:
            return try CameraIntrinsics(
                fx: fy,
                fy: fx,
                cx: cy,
                cy: Double(sourceSize.width) - cx
            )
        case .upsideDown:
            return try CameraIntrinsics(
                fx: fx,
                fy: fy,
                cx: Double(sourceSize.width) - cx,
                cy: Double(sourceSize.height) - cy
            )
        }
    }

    private enum CodingKeys: String, CodingKey {
        case fx, fy, cx, cy
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let fx = try container.decode(Double.self, forKey: .fx)
        let fy = try container.decode(Double.self, forKey: .fy)
        let cx = try container.decode(Double.self, forKey: .cx)
        let cy = try container.decode(Double.self, forKey: .cy)
        do {
            try self.init(fx: fx, fy: fy, cx: cx, cy: cy)
        } catch {
            throw DecodingError.dataCorrupted(
                .init(codingPath: decoder.codingPath, debugDescription: "Invalid camera intrinsics")
            )
        }
    }
}

public enum BackProjection {
    /// Camera coordinates: X right, Y down, Z forward, metres.
    public static func point(
        u: Double,
        v: Double,
        depth: Double,
        intrinsics: CameraIntrinsics
    ) -> Vector3? {
        guard u.isFinite, v.isFinite, depth.isFinite, depth > 0 else { return nil }
        return Vector3(
            x: (u - intrinsics.cx) * depth / intrinsics.fx,
            y: (v - intrinsics.cy) * depth / intrinsics.fy,
            z: depth
        )
    }

    public static func radialDistance(
        u: Double,
        v: Double,
        depth: Double,
        intrinsics: CameraIntrinsics
    ) -> Double? {
        point(u: u, v: v, depth: depth, intrinsics: intrinsics)?.magnitude
    }
}
