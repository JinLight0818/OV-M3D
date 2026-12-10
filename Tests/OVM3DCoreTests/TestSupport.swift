import XCTest
@testable import OVM3DCore

func makeDepth(
    width: Int,
    height: Int,
    value: Float = 2
) throws -> DepthMap {
    try DepthMap(
        width: width,
        height: height,
        values: [Float](repeating: value, count: width * height)
    )
}

func makeDepth(
    width: Int,
    height: Int,
    values: [Float],
    confidence: [Float]? = nil
) throws -> DepthMap {
    try DepthMap(
        width: width,
        height: height,
        values: values,
        confidence: confidence
    )
}

func makeIntrinsics(
    fx: Double = 500,
    fy: Double = 500,
    cx: Double = 320,
    cy: Double = 240
) throws -> CameraIntrinsics {
    try CameraIntrinsics(fx: fx, fy: fy, cx: cx, cy: cy)
}

func assertClose(
    _ actual: Double,
    _ expected: Double,
    accuracy: Double = 0.000_001,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertEqual(actual, expected, accuracy: accuracy, file: file, line: line)
}

func assertClose(
    _ actual: Float,
    _ expected: Float,
    accuracy: Float = 0.000_001,
    file: StaticString = #filePath,
    line: UInt = #line
) {
    XCTAssertEqual(actual, expected, accuracy: accuracy, file: file, line: line)
}

func sampleRecord() -> SnapshotRecord {
    SnapshotRecord(
        timestampUTC: "2026-12-10T00:00:00.000Z",
        source: "camera",
        mode: "lidar",
        frameIndex: 7,
        objects: [
            SnapshotObject(
                trackID: 1,
                label: "аяга",
                confidence: 0.9,
                box: BoundingBox(x1: 10, y1: 10, x2: 50, y2: 50),
                xyzM: [0.1, 0.2, 1.5],
                distanceM: 1.52,
                widthCM: 10,
                heightCM: 8
            ),
        ],
        pairs: [SnapshotPair(ids: [1, 2], distanceM: 0.6)],
        rulerMeasurements: [
            SnapshotRuler(
                frameIndex: 7,
                a: SnapshotRulerPoint(u: 50, v: 60, side: "rgb"),
                b: SnapshotRulerPoint(u: 120, v: 60, side: "rgb"),
                distanceM: 0.8,
                deltaXM: 0.7,
                deltaYM: 0,
                deltaZM: 0.2
            ),
        ],
        calibrated: true,
        intrinsics: SnapshotIntrinsics(fx: 600, fy: 600, cx: 160, cy: 120),
        imageSize: [320, 240],
        prompts: ["cup", "phone"],
        depthDevice: "LiDAR",
        detectorDevice: "Neural Engine",
        depthFrameIndex: 6,
        depthEveryNFrames: 2,
        scale: 1.0
    )
}
