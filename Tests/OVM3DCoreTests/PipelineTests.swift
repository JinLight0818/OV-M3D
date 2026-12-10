import XCTest
@testable import OVM3DCore

final class PipelineTests: XCTestCase {
    private func detection(
        x1: Double,
        y1: Double,
        x2: Double,
        y2: Double,
        label: String = "cup",
        confidence: Double = 0.9
    ) -> DetectionInput {
        DetectionInput(
            box: BoundingBox(x1: x1, y1: y1, x2: x2, y2: y2),
            confidence: confidence,
            label: label
        )
    }

    func testAnalyzerMeasuresOneTrackedObject() throws {
        let analyzer = FrameAnalyzer()
        let depth = try makeDepth(width: 100, height: 100, value: 2)
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let result = try analyzer.analyze(
            detections: [detection(x1: 30, y1: 30, x2: 70, y2: 70)],
            depth: depth,
            imageSize: PixelSize(width: 100, height: 100),
            intrinsics: k,
            frameIndex: 3,
            sourceID: "lidar|portrait",
            mode: .object
        )
        XCTAssertEqual(result.frameIndex, 3)
        XCTAssertEqual(result.objects.count, 1)
        XCTAssertEqual(result.objects[0].trackID, 1)
        assertClose(result.objects[0].geometry.z, 2)
        assertClose(result.objects[0].geometry.widthCM, 80)
        assertClose(result.objects[0].geometry.heightCM, 80)
    }

    func testAnalyzerBuildsPairwiseDistance() throws {
        let analyzer = FrameAnalyzer()
        let depth = try makeDepth(width: 100, height: 100, value: 2)
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let result = try analyzer.analyze(
            detections: [
                detection(x1: 10, y1: 10, x2: 30, y2: 30),
                detection(x1: 70, y1: 70, x2: 90, y2: 90, label: "phone"),
            ],
            depth: depth,
            imageSize: PixelSize(width: 100, height: 100),
            intrinsics: k,
            frameIndex: 1,
            sourceID: "lidar",
            mode: .both
        )
        XCTAssertEqual(result.objects.count, 2)
        XCTAssertEqual(result.pairs.count, 1)
        let expected = (1.2 * 1.2 + 1.2 * 1.2).squareRoot()
        assertClose(result.pairs[0].distanceM, expected)
        XCTAssertEqual(result.pairs[0].ids, [1, 2])
    }

    func testRulerOnlyModeDoesNotEmitObjects() throws {
        let analyzer = FrameAnalyzer()
        let depth = try makeDepth(width: 100, height: 100, value: 2)
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let result = try analyzer.analyze(
            detections: [detection(x1: 30, y1: 30, x2: 70, y2: 70)],
            depth: depth,
            imageSize: PixelSize(width: 100, height: 100),
            intrinsics: k,
            frameIndex: 1,
            sourceID: "lidar",
            mode: .ruler
        )
        XCTAssertTrue(result.objects.isEmpty)
        XCTAssertTrue(result.pairs.isEmpty)
    }

    func testCalibrationScaleIsAppliedToRawDepth() throws {
        let analyzer = FrameAnalyzer()
        let depth = try makeDepth(width: 100, height: 100, value: 2)
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let result = try analyzer.analyze(
            detections: [detection(x1: 30, y1: 30, x2: 70, y2: 70)],
            depth: depth,
            imageSize: PixelSize(width: 100, height: 100),
            intrinsics: k,
            depthScale: 1.5,
            frameIndex: 1,
            sourceID: "mono",
            mode: .object
        )
        assertClose(result.objects[0].geometry.z, 3)
    }

    func testSourceChangeResetsSmoothingHistory() throws {
        let parameters = SmoothingParameters(
            alpha: 0.2,
            maximumJumpMeters: 10,
            maximumDepthRelativeJump: 10,
            maximumDimensionRelativeJump: 10
        )
        let analyzer = FrameAnalyzer(
            smoothing: TrackSmoother(parameters: parameters)
        )
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let box = detection(x1: 30, y1: 30, x2: 70, y2: 70)
        let firstDepth = try makeDepth(width: 100, height: 100, value: 1)
        _ = try analyzer.analyze(
            detections: [box],
            depth: firstDepth,
            imageSize: PixelSize(width: 100, height: 100),
            intrinsics: k,
            frameIndex: 1,
            sourceID: "portrait",
            mode: .object
        )
        let secondDepth = try makeDepth(width: 100, height: 100, value: 3)
        let result = try analyzer.analyze(
            detections: [box],
            depth: secondDepth,
            imageSize: PixelSize(width: 100, height: 100),
            intrinsics: k,
            frameIndex: 2,
            sourceID: "landscape",
            mode: .object
        )
        assertClose(result.objects[0].geometry.z, 3)
    }

    func testAllInvalidDepthGivesNoObjects() throws {
        let analyzer = FrameAnalyzer()
        let depth = try makeDepth(width: 100, height: 100, value: 0)
        let k = try makeIntrinsics(fx: 100, fy: 100, cx: 50, cy: 50)
        let result = try analyzer.analyze(
            detections: [detection(x1: 30, y1: 30, x2: 70, y2: 70)],
            depth: depth,
            imageSize: PixelSize(width: 100, height: 100),
            intrinsics: k,
            frameIndex: 1,
            sourceID: "lidar",
            mode: .object
        )
        XCTAssertTrue(result.objects.isEmpty)
    }

    func testInvalidScaleThrows() throws {
        let analyzer = FrameAnalyzer()
        let depth = try makeDepth(width: 10, height: 10, value: 2)
        let k = try makeIntrinsics()
        XCTAssertThrowsError(
            try analyzer.analyze(
                detections: [],
                depth: depth,
                imageSize: PixelSize(width: 10, height: 10),
                intrinsics: k,
                depthScale: 0,
                frameIndex: 1,
                sourceID: "lidar",
                mode: .object
            )
        )
    }

    func testImageCoordinatesAreScaledToDepthResolution() throws {
        let analyzer = FrameAnalyzer()
        let depth = try makeDepth(width: 50, height: 50, value: 2)
        let k = try makeIntrinsics(fx: 200, fy: 200, cx: 100, cy: 100)
        let result = try analyzer.analyze(
            detections: [detection(x1: 60, y1: 60, x2: 140, y2: 140)],
            depth: depth,
            imageSize: PixelSize(width: 200, height: 200),
            intrinsics: k,
            frameIndex: 1,
            sourceID: "lidar",
            mode: .object
        )
        let measurement = try XCTUnwrap(result.objects.first)
        assertClose(measurement.geometry.z, 2)
        assertClose(measurement.geometry.widthCM, 80)
        assertClose(measurement.geometry.x, 0)
        assertClose(measurement.geometry.y, 0)
    }
}

final class MailboxTests: XCTestCase {
    func testMailboxKeepsOnlyLatestValue() {
        let mailbox = LatestMailbox<Int>()
        mailbox.put(1)
        mailbox.put(2)
        mailbox.put(3)
        XCTAssertEqual(mailbox.take(), 3)
        XCTAssertTrue(mailbox.isEmpty)
        XCTAssertNil(mailbox.take())
        let statistics = mailbox.statistics
        XCTAssertEqual(statistics.put, 3)
        XCTAssertEqual(statistics.take, 1)
    }
}
