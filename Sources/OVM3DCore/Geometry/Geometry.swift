import Foundation

public struct Vector3: Codable, Equatable, Sendable {
    public var x: Double
    public var y: Double
    public var z: Double

    public init(x: Double, y: Double, z: Double) {
        self.x = x
        self.y = y
        self.z = z
    }

    public var magnitude: Double {
        (x * x + y * y + z * z).squareRoot()
    }

    public static let zero = Vector3(x: 0, y: 0, z: 0)

    public func distance(to other: Vector3) -> Double {
        Vector3(x: x - other.x, y: y - other.y, z: z - other.z).magnitude
    }
}

public struct PixelPoint: Codable, Equatable, Sendable {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    public var isFinite: Bool {
        x.isFinite && y.isFinite
    }
}

public struct PixelSize: Codable, Equatable, Sendable {
    public var width: Int
    public var height: Int

    public init(width: Int, height: Int) {
        self.width = width
        self.height = height
    }

    public var isValid: Bool {
        width > 0 && height > 0
    }

    public var aspectRatio: Double {
        guard height > 0 else { return 0 }
        return Double(width) / Double(height)
    }
}

public enum GeometryError: Error, Equatable {
    case invalidSize
    case invalidIntrinsics
    case invalidBox
    case invalidPoint
    case invalidDepthMap
    case invalidParameter
}

public struct BoundingBox: Codable, Equatable, Sendable {
    public var x1: Double
    public var y1: Double
    public var x2: Double
    public var y2: Double

    public init(x1: Double, y1: Double, x2: Double, y2: Double) {
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
    }

    public init(center: PixelPoint, width: Double, height: Double) {
        self.init(
            x1: center.x - width / 2,
            y1: center.y - height / 2,
            x2: center.x + width / 2,
            y2: center.y + height / 2
        )
    }

    public var width: Double { max(0, x2 - x1) }
    public var height: Double { max(0, y2 - y1) }
    public var area: Double { width * height }
    public var center: PixelPoint { PixelPoint(x: (x1 + x2) / 2, y: (y1 + y2) / 2) }

    public var isFinite: Bool {
        x1.isFinite && y1.isFinite && x2.isFinite && y2.isFinite
    }

    public var isValid: Bool {
        isFinite && x2 > x1 && y2 > y1
    }

    public var corners: [PixelPoint] {
        [
            PixelPoint(x: x1, y: y1),
            PixelPoint(x: x2, y: y1),
            PixelPoint(x: x2, y: y2),
            PixelPoint(x: x1, y: y2),
        ]
    }

    public func clipped(to size: PixelSize) -> BoundingBox? {
        guard size.isValid, isFinite else { return nil }
        let box = BoundingBox(
            x1: min(max(x1, 0), Double(size.width)),
            y1: min(max(y1, 0), Double(size.height)),
            x2: min(max(x2, 0), Double(size.width)),
            y2: min(max(y2, 0), Double(size.height))
        )
        return box.isValid ? box : nil
    }

    public func scaled(from source: PixelSize, to destination: PixelSize) -> BoundingBox? {
        guard source.isValid, destination.isValid, isFinite else { return nil }
        let sx = Double(destination.width) / Double(source.width)
        let sy = Double(destination.height) / Double(source.height)
        return BoundingBox(x1: x1 * sx, y1: y1 * sy, x2: x2 * sx, y2: y2 * sy)
    }

    public func intersection(with other: BoundingBox) -> BoundingBox? {
        guard isValid, other.isValid else { return nil }
        let box = BoundingBox(
            x1: max(x1, other.x1),
            y1: max(y1, other.y1),
            x2: min(x2, other.x2),
            y2: min(y2, other.y2)
        )
        return box.isValid ? box : nil
    }

    public func union(with other: BoundingBox) -> BoundingBox? {
        guard isValid, other.isValid else { return nil }
        return BoundingBox(
            x1: min(x1, other.x1),
            y1: min(y1, other.y1),
            x2: max(x2, other.x2),
            y2: max(y2, other.y2)
        )
    }

    public func intersectionOverUnion(with other: BoundingBox) -> Double {
        guard let overlap = intersection(with: other) else { return 0 }
        let unionArea = area + other.area - overlap.area
        guard unionArea > 0 else { return 0 }
        return overlap.area / unionArea
    }

    private enum CodingKeys: String, CodingKey {
        case x1, y1, x2, y2
    }

    public init(from decoder: Decoder) throws {
        if let single = try? decoder.singleValueContainer(),
           let values = try? single.decode([Double].self),
           values.count == 4 {
            x1 = values[0]
            y1 = values[1]
            x2 = values[2]
            y2 = values[3]
            return
        }
        let container = try decoder.container(keyedBy: CodingKeys.self)
        x1 = try container.decode(Double.self, forKey: .x1)
        y1 = try container.decode(Double.self, forKey: .y1)
        x2 = try container.decode(Double.self, forKey: .x2)
        y2 = try container.decode(Double.self, forKey: .y2)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode([x1, y1, x2, y2])
    }
}
