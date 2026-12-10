import XCTest
@testable import OVM3DCore

final class ExportTests: XCTestCase {
    private var temporaryDirectory: URL!

    override func setUpWithError() throws {
        temporaryDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ovm3d-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: temporaryDirectory,
            withIntermediateDirectories: true
        )
    }

    override func tearDownWithError() throws {
        if let temporaryDirectory {
            try? FileManager.default.removeItem(at: temporaryDirectory)
        }
    }

    func testSnapshotContainsEveryPythonSchemaKey() throws {
        let record = sampleRecord()
        let data = try JSONCoding.data(record)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        let required = [
            "schema_version", "timestamp_utc", "source", "mode", "frame_index",
            "objects", "pairs", "calibrated", "intrinsics", "image_size",
            "prompts", "depth_device", "detector_device", "ruler_measurements",
            "depth_frame_index", "sensor", "tof_seq", "tof_age_ms", "tof_status",
            "depth_every_n_frames", "scale", "shift_m",
        ]
        for key in required {
            XCTAssertTrue(object.keys.contains(key), "missing \(key)")
        }
        XCTAssertTrue(object["sensor"] is NSNull)
        XCTAssertEqual(object["schema_version"] as? Int, 1)
    }

    func testSnapshotRoundTripsMongolianAndMeasurements() throws {
        let record = sampleRecord()
        let data = try JSONCoding.data(record)
        let decoded = try JSONDecoder().decode(SnapshotRecord.self, from: data)
        XCTAssertEqual(decoded, record)
        XCTAssertEqual(decoded.objects[0].label, "аяга")
        XCTAssertEqual(decoded.rulerMeasurements[0].a.side, "rgb")
        XCTAssertEqual(decoded.objects[0].xyzM, [0.1, 0.2, 1.5])
    }

    func testSnapshotWriterProducesAtomicJSONAndCSV() throws {
        let writer = SnapshotWriter(directory: temporaryDirectory)
        let files = try writer.write(record: sampleRecord(), stem: "snap")
        XCTAssertTrue(FileManager.default.fileExists(atPath: files.jsonURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: try XCTUnwrap(files.csvURL).path))
        let json = try JSONDecoder().decode(
            SnapshotRecord.self,
            from: Data(contentsOf: files.jsonURL)
        )
        XCTAssertEqual(json.frameIndex, 7)
        let leftovers = try FileManager.default.contentsOfDirectory(
            at: temporaryDirectory,
            includingPropertiesForKeys: nil
        ).filter { $0.lastPathComponent.contains(".tmp") }
        XCTAssertTrue(leftovers.isEmpty)
    }

    func testCSVStartsWithUTF8BOMAndExpectedHeader() throws {
        let data = try CSVExporter.data(for: sampleRecord())
        XCTAssertTrue(data.starts(with: [0xEF, 0xBB, 0xBF]))
        let text = try XCTUnwrap(String(data: data.dropFirst(3), encoding: .utf8))
        let lines = text.components(separatedBy: "\r\n")
        XCTAssertEqual(
            lines[0],
            "kind,timestamp_utc,source,frame_index,mode,track_id,pair_ids,label,confidence,x_m,y_m,z_m,distance_m,width_cm,height_cm,a_u,a_v,b_u,b_v,a_side,b_side,delta_x_m,delta_y_m,delta_z_m,depth_device,detector_device,prompts"
        )
        XCTAssertTrue(text.contains(",аяга,"))
        XCTAssertTrue(text.contains("\"cup, phone\""))
    }

    func testCSVContainsObjectPairAndRulerRows() throws {
        let data = try CSVExporter.data(for: sampleRecord())
        let text = try XCTUnwrap(String(data: data.dropFirst(3), encoding: .utf8))
        let lines = text.components(separatedBy: "\r\n").filter { !$0.isEmpty }
        XCTAssertEqual(lines.count, 4)
        XCTAssertTrue(lines[1].hasPrefix("object,"))
        XCTAssertTrue(lines[2].hasPrefix("pair,"))
        XCTAssertTrue(lines[3].hasPrefix("ruler,"))
        XCTAssertTrue(lines[2].contains("1-2"))
    }

    func testCSVEscapesQuotesAndCommas() throws {
        var record = sampleRecord()
        record.objects[0].label = "аяга, \"том\""
        let data = try CSVExporter.data(for: record)
        let text = try XCTUnwrap(String(data: data.dropFirst(3), encoding: .utf8))
        XCTAssertTrue(text.contains("\"аяга, \"\"том\"\"\""))
    }

    func testSessionDocumentRoundTrips() throws {
        let session = SessionDocument(
            appVersion: "1.0",
            deviceModel: "iPhone15,3",
            systemVersion: "iOS 17.5",
            depthSource: "lidar",
            calibrated: true,
            calibrationScale: nil,
            snapshots: [sampleRecord()]
        )
        let data = try JSONCoding.data(session)
        let decoded = try JSONDecoder().decode(SessionDocument.self, from: data)
        XCTAssertEqual(decoded, session)
        let raw = try XCTUnwrap(String(data: data, encoding: .utf8))
        XCTAssertTrue(raw.contains("\"calibration_scale\" : null"))
        XCTAssertTrue(raw.contains("\"schema_version\" : 1"))
    }

    func testSessionWriterCreatesParentDirectories() throws {
        let url = temporaryDirectory
            .appendingPathComponent("nested", isDirectory: true)
            .appendingPathComponent("session.json")
        let session = SessionDocument(
            appVersion: "1",
            deviceModel: "test",
            systemVersion: "17",
            depthSource: "mono",
            calibrated: false,
            calibrationScale: nil,
            snapshots: []
        )
        try SessionWriter.write(session, to: url)
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
        let decoded = try JSONDecoder().decode(
            SessionDocument.self,
            from: Data(contentsOf: url)
        )
        XCTAssertEqual(decoded.appVersion, "1")
    }

    func testAtomicWriterOverwritesExistingFile() throws {
        let url = temporaryDirectory.appendingPathComponent("atomic.txt")
        try AtomicFileWriter.write(Data("one".utf8), to: url)
        try AtomicFileWriter.write(Data("two".utf8), to: url)
        XCTAssertEqual(try String(contentsOf: url, encoding: .utf8), "two")
    }

    func testTimestampIsUTCISO8601() throws {
        let timestamp = SnapshotTime.string(from: Date(timeIntervalSince1970: 0))
        XCTAssertTrue(timestamp.hasPrefix("1970-01-01T00:00:00"))
        XCTAssertTrue(timestamp.hasSuffix("Z"))
    }
}
