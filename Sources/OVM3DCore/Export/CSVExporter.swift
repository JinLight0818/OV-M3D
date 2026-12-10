import Foundation

public enum CSVExporter {
    public static let columns: [String] = [
        "kind", "timestamp_utc", "source", "frame_index", "mode",
        "track_id", "pair_ids", "label", "confidence",
        "x_m", "y_m", "z_m", "distance_m", "width_cm", "height_cm",
        "a_u", "a_v", "b_u", "b_v", "a_side", "b_side",
        "delta_x_m", "delta_y_m", "delta_z_m",
        "depth_device", "detector_device", "prompts",
    ]

    public static func data(for record: SnapshotRecord) throws -> Data {
        var lines: [String] = [columns.map(escape).joined(separator: ",")]
        let base = baseRow(record)
        for object in record.objects {
            var row = base
            row["kind"] = "object"
            row["track_id"] = String(object.trackID)
            row["label"] = object.label
            row["confidence"] = number(object.confidence)
            row["x_m"] = number(object.xyzM.count > 0 ? object.xyzM[0] : nil)
            row["y_m"] = number(object.xyzM.count > 1 ? object.xyzM[1] : nil)
            row["z_m"] = number(object.xyzM.count > 2 ? object.xyzM[2] : nil)
            row["distance_m"] = number(object.distanceM)
            row["width_cm"] = number(object.widthCM)
            row["height_cm"] = number(object.heightCM)
            lines.append(render(row))
        }
        for pair in record.pairs {
            var row = base
            row["kind"] = "pair"
            row["pair_ids"] = pair.ids.map(String.init).joined(separator: "-")
            row["distance_m"] = number(pair.distanceM)
            lines.append(render(row))
        }
        for ruler in record.rulerMeasurements {
            var row = base
            row["kind"] = "ruler"
            row["frame_index"] = String(ruler.frameIndex)
            row["distance_m"] = number(ruler.distanceM)
            row["a_u"] = number(ruler.a.u)
            row["a_v"] = number(ruler.a.v)
            row["b_u"] = number(ruler.b.u)
            row["b_v"] = number(ruler.b.v)
            row["a_side"] = ruler.a.side
            row["b_side"] = ruler.b.side
            row["delta_x_m"] = number(ruler.deltaXM)
            row["delta_y_m"] = number(ruler.deltaYM)
            row["delta_z_m"] = number(ruler.deltaZM)
            lines.append(render(row))
        }
        let text = lines.joined(separator: "\r\n") + "\r\n"
        guard var data = text.data(using: .utf8) else {
            throw CocoaError(.fileWriteInapplicableStringEncoding)
        }
        data.insert(contentsOf: [0xEF, 0xBB, 0xBF], at: 0)
        return data
    }

    private static func baseRow(_ record: SnapshotRecord) -> [String: String] {
        [
            "kind": "",
            "timestamp_utc": record.timestampUTC,
            "source": record.source,
            "frame_index": String(record.frameIndex),
            "mode": record.mode,
            "track_id": "",
            "pair_ids": "",
            "label": "",
            "confidence": "",
            "x_m": "",
            "y_m": "",
            "z_m": "",
            "distance_m": "",
            "width_cm": "",
            "height_cm": "",
            "a_u": "",
            "a_v": "",
            "b_u": "",
            "b_v": "",
            "a_side": "",
            "b_side": "",
            "delta_x_m": "",
            "delta_y_m": "",
            "delta_z_m": "",
            "depth_device": record.depthDevice,
            "detector_device": record.detectorDevice,
            "prompts": record.prompts.joined(separator: ", "),
        ]
    }

    private static func render(_ row: [String: String]) -> String {
        columns.map { escape(row[$0] ?? "") }.joined(separator: ",")
    }

    private static func escape(_ value: String) -> String {
        guard value.contains(",") || value.contains("\"")
                || value.contains("\n") || value.contains("\r") else {
            return value
        }
        return "\"" + value.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }

    private static func number(_ value: Double?) -> String {
        guard let value, value.isFinite else { return "" }
        if value == value.rounded() && abs(value) < 1e15 {
            return String(format: "%.1f", locale: Locale(identifier: "en_US_POSIX"), value)
        }
        return String(format: "%.10g", locale: Locale(identifier: "en_US_POSIX"), value)
    }
}
