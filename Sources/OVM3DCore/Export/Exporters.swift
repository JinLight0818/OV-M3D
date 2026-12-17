import Foundation

public struct SessionDocument: Codable, Equatable, Sendable {
    public static let schemaVersion = 1

    public var schemaVersion: Int
    public var exportedAtUTC: String
    public var appVersion: String
    public var deviceModel: String
    public var systemVersion: String
    public var depthSource: String
    public var calibrated: Bool
    public var calibrationScale: Double?
    public var snapshots: [SnapshotRecord]

    public init(
        schemaVersion: Int = SessionDocument.schemaVersion,
        exportedAtUTC: String = SnapshotTime.now(),
        appVersion: String,
        deviceModel: String,
        systemVersion: String,
        depthSource: String,
        calibrated: Bool,
        calibrationScale: Double?,
        snapshots: [SnapshotRecord]
    ) {
        self.schemaVersion = schemaVersion
        self.exportedAtUTC = exportedAtUTC
        self.appVersion = appVersion
        self.deviceModel = deviceModel
        self.systemVersion = systemVersion
        self.depthSource = depthSource
        self.calibrated = calibrated
        self.calibrationScale = calibrationScale
        self.snapshots = snapshots
    }

    private enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case exportedAtUTC = "exported_at_utc"
        case appVersion = "app_version"
        case deviceModel = "device_model"
        case systemVersion = "system_version"
        case depthSource = "depth_source"
        case calibrated
        case calibrationScale = "calibration_scale"
        case snapshots
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(schemaVersion, forKey: .schemaVersion)
        try container.encode(exportedAtUTC, forKey: .exportedAtUTC)
        try container.encode(appVersion, forKey: .appVersion)
        try container.encode(deviceModel, forKey: .deviceModel)
        try container.encode(systemVersion, forKey: .systemVersion)
        try container.encode(depthSource, forKey: .depthSource)
        try container.encode(calibrated, forKey: .calibrated)
        if let calibrationScale {
            try container.encode(calibrationScale, forKey: .calibrationScale)
        } else {
            try container.encodeNil(forKey: .calibrationScale)
        }
        try container.encode(snapshots, forKey: .snapshots)
    }
}

public struct SnapshotFiles: Equatable, Sendable {
    public var jsonURL: URL
    public var csvURL: URL?

    public init(jsonURL: URL, csvURL: URL? = nil) {
        self.jsonURL = jsonURL
        self.csvURL = csvURL
    }
}

public final class SnapshotWriter {
    public let directory: URL

    public init(directory: URL) {
        self.directory = directory
    }

    @discardableResult
    public func write(
        record: SnapshotRecord,
        stem: String? = nil,
        includeCSV: Bool = true
    ) throws -> SnapshotFiles {
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true
        )
        let base = stem ?? (
            Self.filenameTimestamp(Date())
                + "-"
                + String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12))
        )
        let jsonURL = directory.appendingPathComponent(base).appendingPathExtension("json")
        let json = try JSONCoding.data(record)
        try AtomicFileWriter.write(json, to: jsonURL)

        var csvURL: URL?
        if includeCSV {
            let url = directory.appendingPathComponent(base).appendingPathExtension("csv")
            let csv = try CSVExporter.data(for: record)
            try AtomicFileWriter.write(csv, to: url)
            csvURL = url
        }
        return SnapshotFiles(jsonURL: jsonURL, csvURL: csvURL)
    }

    public static func filenameTimestamp(_ date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: date)
    }
}

public enum AtomicFileWriter {
    public static func write(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url, options: .atomic)
    }
}

public enum SessionWriter {
    public static func write(
        _ document: SessionDocument,
        to url: URL
    ) throws {
        let data = try JSONCoding.data(document)
        try AtomicFileWriter.write(data, to: url)
    }
}
