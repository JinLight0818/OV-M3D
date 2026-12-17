import Foundation

public struct AspectFillMapper: Equatable, Sendable {
    public let viewSize: PixelSize
    public let imageSize: PixelSize
    public let scale: Double
    public let displayedImageRect: BoundingBox

    public init(viewSize: PixelSize, imageSize: PixelSize) throws {
        guard viewSize.isValid, imageSize.isValid else {
            throw GeometryError.invalidSize
        }
        self.viewSize = viewSize
        self.imageSize = imageSize
        scale = max(
            Double(viewSize.width) / Double(imageSize.width),
            Double(viewSize.height) / Double(imageSize.height)
        )
        let displayedWidth = Double(imageSize.width) * scale
        let displayedHeight = Double(imageSize.height) * scale
        let originX = (Double(viewSize.width) - displayedWidth) / 2
        let originY = (Double(viewSize.height) - displayedHeight) / 2
        displayedImageRect = BoundingBox(
            x1: originX,
            y1: originY,
            x2: originX + displayedWidth,
            y2: originY + displayedHeight
        )
    }

    public func viewPoint(fromImage point: PixelPoint) -> PixelPoint {
        PixelPoint(
            x: displayedImageRect.x1 + point.x * scale,
            y: displayedImageRect.y1 + point.y * scale
        )
    }

    public func imagePoint(fromView point: PixelPoint) -> PixelPoint? {
        guard point.isFinite,
              point.x >= 0, point.x <= Double(viewSize.width),
              point.y >= 0, point.y <= Double(viewSize.height) else {
            return nil
        }
        let imagePoint = PixelPoint(
            x: (point.x - displayedImageRect.x1) / scale,
            y: (point.y - displayedImageRect.y1) / scale
        )
        guard imagePoint.x >= 0, imagePoint.x < Double(imageSize.width),
              imagePoint.y >= 0, imagePoint.y < Double(imageSize.height) else {
            return nil
        }
        return imagePoint
    }

    public func viewBox(fromImage box: BoundingBox) -> BoundingBox {
        let topLeft = viewPoint(fromImage: PixelPoint(x: box.x1, y: box.y1))
        let bottomRight = viewPoint(fromImage: PixelPoint(x: box.x2, y: box.y2))
        return BoundingBox(
            x1: topLeft.x,
            y1: topLeft.y,
            x2: bottomRight.x,
            y2: bottomRight.y
        )
    }

    public func imageBox(fromView box: BoundingBox) -> BoundingBox {
        BoundingBox(
            x1: (box.x1 - displayedImageRect.x1) / scale,
            y1: (box.y1 - displayedImageRect.y1) / scale,
            x2: (box.x2 - displayedImageRect.x1) / scale,
            y2: (box.y2 - displayedImageRect.y1) / scale
        )
    }
}

public struct RGBA8: Equatable, Sendable {
    public var r: UInt8
    public var g: UInt8
    public var b: UInt8
    public var a: UInt8

    public init(r: UInt8, g: UInt8, b: UInt8, a: UInt8 = 255) {
        self.r = r
        self.g = g
        self.b = b
        self.a = a
    }
}

public enum DepthColorMap {
    public static func color(
        depth: Float,
        range: ClosedRange<Float> = 0.2...5.0
    ) -> RGBA8 {
        guard depth.isFinite, depth > 0 else {
            return RGBA8(r: 0, g: 0, b: 0, a: 0)
        }
        let lower = range.lowerBound
        let upper = max(range.upperBound, lower + 0.000_001)
        let normalized = min(max((depth - lower) / (upper - lower), 0), 1)
        let stops: [(Float, RGBA8)] = [
            (0.0, RGBA8(r: 20, g: 40, b: 180)),
            (0.25, RGBA8(r: 0, g: 190, b: 230)),
            (0.50, RGBA8(r: 40, g: 220, b: 80)),
            (0.75, RGBA8(r: 250, g: 210, b: 20)),
            (1.0, RGBA8(r: 240, g: 60, b: 30)),
        ]
        for index in 0..<(stops.count - 1) {
            let left = stops[index]
            let right = stops[index + 1]
            if normalized >= left.0 && normalized <= right.0 {
                let span = right.0 - left.0
                let t = span > 0 ? (normalized - left.0) / span : 0
                return RGBA8(
                    r: interpolate(left.1.r, right.1.r, t),
                    g: interpolate(left.1.g, right.1.g, t),
                    b: interpolate(left.1.b, right.1.b, t),
                    a: 255
                )
            }
        }
        return stops.last!.1
    }

    public static func rgbaBytes(
        for depth: DepthMap,
        range: ClosedRange<Float> = 0.2...5.0
    ) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: depth.width * depth.height * 4)
        for index in 0..<(depth.width * depth.height) {
            let color = color(depth: depth.values[index], range: range)
            let offset = index * 4
            bytes[offset] = color.r
            bytes[offset + 1] = color.g
            bytes[offset + 2] = color.b
            bytes[offset + 3] = color.a
        }
        return bytes
    }

    private static func interpolate(_ left: UInt8, _ right: UInt8, _ t: Float) -> UInt8 {
        UInt8(clamping: Int(round(Float(left) + (Float(right) - Float(left)) * t)))
    }
}
