import CoreGraphics
import Foundation
import OVM3DCore
import UIKit

enum CameraStatus: Equatable {
    case idle
    case requestingPermission
    case denied
    case starting
    case running
    case interrupted(String)
    case failed(String)

    var title: String {
        switch self {
        case .idle: return "Камер бэлэн биш"
        case .requestingPermission: return "Камерын зөвшөөрөл хүлээж байна"
        case .denied: return "Камерын зөвшөөрөл өгөөгүй"
        case .starting: return "Камер эхэлж байна"
        case .running: return ""
        case .interrupted: return "Камер түр зогссон"
        case .failed: return "Камерын алдаа"
        }
    }

    var message: String {
        switch self {
        case .idle:
            return "Камерыг эхлүүлэхийн тулд доорх товчийг дарна уу."
        case .requestingPermission:
            return "iOS камер ашиглах зөвшөөрөл асууж байна."
        case .denied:
            return "Тохиргоо → OV-M3D → Камер замаар зөвшөөрөл өгнө үү."
        case .starting:
            return "ARKit камерыг бэлтгэж байна."
        case .running:
            return ""
        case .interrupted(let reason):
            return reason
        case .failed(let message):
            return message
        }
    }

    var showsCard: Bool {
        self != .running
    }
}

struct ModelAvailability {
    var detectorAvailable = false
    var depthModelAvailable = false
    var detectorMessage: String?
    var depthMessage: String?
    var classes: [String] = []

    var hasDetectorProblem: Bool { !detectorAvailable }
    var hasDepthProblem: Bool { !depthModelAvailable }
}

struct FrameUpdate {
    var frameIndex: Int
    var objects: [ObjectMeasurement]
    var pairs: [ObjectPair]
    var ruler: RulerMeasurement?
    var rulerA: PixelPoint?
    var rulerB: PixelPoint?
    var imageSize: PixelSize
    var sensorImageSize: PixelSize
    var intrinsics: CameraIntrinsics
    var depthFrameIndex: Int
    var mode: MeasurementMode
    var depthSource: DepthSource
    var depthDevice: String
    var detectorDevice: String
    var prompts: [String]
    var calibrated: Bool
    var scale: Double
    var fps: Double
    var latencyMilliseconds: Double
    var depthPreview: CGImage?
}

enum CalibrationPurpose: Equatable {
    case monocularTape
    case lidarVerification
}

struct CalibrationPrompt: Identifiable {
    let id = UUID()
    var predictedDepthM: Double
    var imagePoint: PixelPoint
    var purpose: CalibrationPurpose
}

struct AlertMessage: Identifiable {
    let id = UUID()
    var title: String
    var message: String
}

enum AppPreferences {
    private static let classesKey = "mn.ovm3d.selectedClasses"

    static func selectedClasses() -> [String]? {
        UserDefaults.standard.stringArray(forKey: classesKey)
    }

    static func save(classes: [String]) {
        UserDefaults.standard.set(classes, forKey: classesKey)
    }
}

enum AppDirectories {
    static var documents: URL {
        let base = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        return base.appendingPathComponent("OVM3D", isDirectory: true)
    }
}

enum DeviceIdentity {
    static var modelIdentifier: String {
        var info = utsname()
        uname(&info)
        let mirror = Mirror(reflecting: info.machine)
        return mirror.children.reduce(into: "") { result, element in
            guard let value = element.value as? Int8, value != 0 else { return }
            result.append(Character(UnicodeScalar(UInt8(bitPattern: value))))
        }
    }

    static var displayName: String {
        let identifier = modelIdentifier
        return identifier.isEmpty ? UIDevice.current.model : identifier
    }
}
