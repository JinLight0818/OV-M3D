import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import ImageIO
import OVM3DCore

enum ImageFactory {
    static let context = CIContext(options: [.cacheIntermediates: false])

    // VERIFY-ON-MAC: CIImage orientation must match CameraIntrinsics.rotated.
    static func orientedCGImage(
        from pixelBuffer: CVPixelBuffer,
        rotation: ImageRotation
    ) -> CGImage? {
        let source = CIImage(cvPixelBuffer: pixelBuffer)
        let oriented: CIImage
        switch rotation {
        case .up:
            oriented = source
        case .clockwise:
            oriented = source.oriented(.right)
        case .counterClockwise:
            oriented = source.oriented(.left)
        case .upsideDown:
            oriented = source.oriented(.down)
        }
        return context.createCGImage(oriented, from: oriented.extent)
    }

    static func pixelBuffer(
        from image: CGImage,
        width: Int,
        height: Int
    ) -> CVPixelBuffer? {
        guard width > 0, height > 0 else { return nil }
        let attributes: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
            kCVPixelBufferIOSurfacePropertiesKey: [:],
        ]
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            attributes as CFDictionary,
            &buffer
        )
        guard status == kCVReturnSuccess, let buffer else { return nil }
        let source = CIImage(cgImage: image)
        let scaleX = CGFloat(width) / source.extent.width
        let scaleY = CGFloat(height) / source.extent.height
        let resized = source
            .transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
        context.render(resized, to: buffer)
        return buffer
    }

    static func cgImage(from rgba: [UInt8], width: Int, height: Int) -> CGImage? {
        guard width > 0, height > 0, rgba.count == width * height * 4 else {
            return nil
        }
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData) else { return nil }
        return CGImage(
            width: width,
            height: height,
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider,
            decode: nil,
            shouldInterpolate: true,
            intent: .defaultIntent
        )
    }

    static func pngData(from image: CGImage) -> Data? {
        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(
            data,
            "public.png" as CFString,
            1,
            nil
        ) else {
            return nil
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { return nil }
        return data as Data
    }
}

extension PixelPoint {
    func scaled(from source: PixelSize, to target: PixelSize) -> PixelPoint {
        guard source.isValid, target.isValid else { return self }
        return PixelPoint(
            x: x * Double(target.width) / Double(source.width),
            y: y * Double(target.height) / Double(source.height)
        )
    }
}
