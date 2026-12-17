import AVFoundation

/// Official AVFoundation intrinsic-matrix delivery switch for an RGB capture path.
/// VERIFY-ON-MAC: must be called on the connection before starting the session;
/// returns false when the connection does not support intrinsic matrix delivery.
enum RGBIntrinsicDelivery {
    @discardableResult
    static func enableIfSupported(on connection: AVCaptureConnection) -> Bool {
        guard connection.isCameraIntrinsicMatrixDeliverySupported else {
            return false
        }
        connection.isCameraIntrinsicMatrixDeliveryEnabled = true
        return true
    }
}
