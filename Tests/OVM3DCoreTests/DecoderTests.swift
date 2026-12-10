import XCTest
@testable import OVM3DCore

final class DecoderTests: XCTestCase {
    private func tensor(
        shape: [Int],
        values: [Float]
    ) throws -> ModelTensor {
        try ModelTensor(shape: shape, values: values)
    }

    func testChannelsFirstRawTensorDecodesOneBox() throws {
        let input = try tensor(
            shape: [1, 5, 2],
            values: [
                320, 100,
                320, 100,
                100, 20,
                50, 20,
                0.9, 0.2,
            ]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decode(
            tensor: input,
            classNames: ["cup"],
            letterbox: letterbox,
            options: YOLODecodingOptions(confidenceThreshold: 0.25)
        )
        XCTAssertEqual(detections.count, 1)
        XCTAssertEqual(detections[0].label, "cup")
        XCTAssertEqual(detections[0].box, BoundingBox(x1: 270, y1: 295, x2: 370, y2: 345))
        assertClose(detections[0].confidence, 0.9)
    }

    func testChannelsLastRawTensorDecodesIdentically() throws {
        let first = try tensor(
            shape: [1, 5, 2],
            values: [
                320, 100,
                320, 100,
                100, 20,
                50, 20,
                0.9, 0.2,
            ]
        )
        let second = try tensor(
            shape: [1, 2, 5],
            values: [
                320, 320, 100, 50, 0.9,
                100, 100, 20, 20, 0.2,
            ]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let options = YOLODecodingOptions(confidenceThreshold: 0.25)
        let a = try YOLODecoder.decode(
            tensor: first,
            classNames: ["cup"],
            letterbox: letterbox,
            options: options
        )
        let b = try YOLODecoder.decode(
            tensor: second,
            classNames: ["cup"],
            letterbox: letterbox,
            options: options
        )
        XCTAssertEqual(a, b)
    }

    func testLetterboxRemovesPaddingFromModelCoordinates() throws {
        let input = try tensor(
            shape: [1, 5, 1],
            values: [320, 320, 100, 50, 0.9]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 1280, height: 720),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detection = try XCTUnwrap(
            YOLODecoder.decode(
                tensor: input,
                classNames: ["cup"],
                letterbox: letterbox,
                options: YOLODecodingOptions(confidenceThreshold: 0.25)
            ).first
        )
        assertClose(detection.box.x1, 540)
        assertClose(detection.box.y1, 310)
        assertClose(detection.box.x2, 740)
        assertClose(detection.box.y2, 410)
    }

    func testNormalizedCoordinatesDecode() throws {
        let input = try tensor(
            shape: [1, 5, 1],
            values: [0.5, 0.5, Float(100.0 / 640.0), Float(50.0 / 640.0), 0.9]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detection = try XCTUnwrap(
            YOLODecoder.decode(
                tensor: input,
                classNames: ["cup"],
                letterbox: letterbox,
                options: YOLODecodingOptions(
                    confidenceThreshold: 0.25,
                    coordinateSpace: .normalized
                )
            ).first
        )
        XCTAssertEqual(detection.box, BoundingBox(x1: 270, y1: 295, x2: 370, y2: 345))
    }

    func testClassAwareNMSKeepsBestOverlapButOtherClassToo() throws {
        let overlap = try tensor(
            shape: [1, 6, 3],
            values: [
                320, 322, 320,
                320, 320, 320,
                100, 100, 100,
                50, 50, 50,
                0.9, 0.8, 0.1,
                0.1, 0.1, 0.7,
            ]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decode(
            tensor: overlap,
            classNames: ["cup", "phone"],
            letterbox: letterbox,
            options: YOLODecodingOptions(confidenceThreshold: 0.25, iouThreshold: 0.45)
        )
        XCTAssertEqual(detections.count, 2)
        XCTAssertEqual(Set(detections.map(\.label)), Set(["cup", "phone"]))
        XCTAssertEqual(detections[0].label, "cup")
        assertClose(detections[0].confidence, 0.9)
    }

    func testSameClassOverlapIsSuppressed() throws {
        let input = try tensor(
            shape: [1, 5, 2],
            values: [
                320, 322,
                320, 320,
                100, 100,
                50, 50,
                0.9, 0.8,
            ]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decode(
            tensor: input,
            classNames: ["cup"],
            letterbox: letterbox,
            options: YOLODecodingOptions(confidenceThreshold: 0.25, iouThreshold: 0.45)
        )
        XCTAssertEqual(detections.count, 1)
        assertClose(detections[0].confidence, 0.9)
    }

    func testEnabledClassIndicesSelectOnlyRequestedClass() throws {
        let input = try tensor(
            shape: [1, 6, 1],
            values: [320, 320, 100, 50, 0.9, 0.8]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decode(
            tensor: input,
            classNames: ["cup", "phone"],
            letterbox: letterbox,
            options: YOLODecodingOptions(
                confidenceThreshold: 0.25,
                enabledClassIndices: [1]
            )
        )
        XCTAssertEqual(detections.count, 1)
        XCTAssertEqual(detections[0].label, "phone")
        assertClose(detections[0].confidence, 0.8)
    }

    func testConfidenceThresholdFilters() throws {
        let input = try tensor(
            shape: [1, 5, 1],
            values: [320, 320, 100, 50, 0.2]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decode(
            tensor: input,
            classNames: ["cup"],
            letterbox: letterbox,
            options: YOLODecodingOptions(confidenceThreshold: 0.25)
        )
        XCTAssertTrue(detections.isEmpty)
    }

    func testWrongChannelCountThrows() throws {
        let input = try tensor(
            shape: [1, 4, 1],
            values: [320, 320, 100, 50]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        XCTAssertThrowsError(
            try YOLODecoder.decode(
                tensor: input,
                classNames: ["cup"],
                letterbox: letterbox
            )
        )
    }

    func testInvalidClassIndexThrows() throws {
        let input = try tensor(
            shape: [1, 5, 1],
            values: [320, 320, 100, 50, 0.9]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        XCTAssertThrowsError(
            try YOLODecoder.decode(
                tensor: input,
                classNames: ["cup"],
                letterbox: letterbox,
                options: YOLODecodingOptions(enabledClassIndices: [4])
            )
        )
    }

    func testSplitConfidenceAndNormalizedCoordinatesDecode() throws {
        let confidence = try tensor(
            shape: [1, 80, 2],
            values: [Float](repeating: 0, count: 80 * 2)
        )
        var confidenceValues = confidence.values
        confidenceValues[0 * 2 + 0] = 0.9 // cup, anchor 0
        confidenceValues[1 * 2 + 0] = 0.1 // phone, anchor 0
        confidenceValues[0 * 2 + 1] = 0.2
        confidenceValues[1 * 2 + 1] = 0.8 // phone, anchor 1
        let scores = try tensor(shape: [1, 80, 2], values: confidenceValues)
        let coordinates = try tensor(
            shape: [1, 4, 2],
            values: [
                0.5, 0.25,
                0.5, 0.25,
                Float(100.0 / 640.0), Float(40.0 / 640.0),
                Float(50.0 / 640.0), Float(20.0 / 640.0),
            ]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decodeSplit(
            confidence: scores,
            coordinates: coordinates,
            classNames: ["cup", "phone"],
            letterbox: letterbox,
            options: YOLODecodingOptions(confidenceThreshold: 0.25)
        )
        XCTAssertEqual(detections.count, 2)
        XCTAssertEqual(detections.map(\.label), ["cup", "phone"])
        assertClose(detections[1].box.x1, 140)
        assertClose(detections[1].box.y1, 150)
        assertClose(detections[1].box.x2, 180)
        assertClose(detections[1].box.y2, 170)
    }

    func testSplitConfidenceAlsoAcceptsAnchorsFirstLayout() throws {
        var scores = [Float](repeating: 0, count: 2 * 80)
        scores[0 * 80 + 0] = 0.9
        scores[1 * 80 + 0] = 0.1
        scores[0 * 80 + 1] = 0.2
        scores[1 * 80 + 1] = 0.8
        let confidence = try tensor(shape: [1, 2, 80], values: scores)
        let coordinates = try tensor(
            shape: [1, 2, 4],
            values: [
                0.5, 0.5, Float(100.0 / 640.0), Float(50.0 / 640.0),
                0.25, 0.25, Float(40.0 / 640.0), Float(20.0 / 640.0),
            ]
        )
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decodeSplit(
            confidence: confidence,
            coordinates: coordinates,
            classNames: ["cup", "phone"],
            letterbox: letterbox,
            options: YOLODecodingOptions(confidenceThreshold: 0.25)
        )
        XCTAssertEqual(detections.count, 2)
        XCTAssertEqual(detections.map(\.label), ["cup", "phone"])
    }

    func testPaddedClassChannelsAreAcceptedForSingleRawTensor() throws {
        let classCount = 2
        let channels = 84
        let anchors = 3
        var values = [Float](repeating: 0, count: channels * anchors)
        func set(_ channel: Int, _ anchor: Int, _ value: Float) {
            values[channel * anchors + anchor] = value
        }
        let boxes: [(Float, Float, Float, Float)] = [
            (320, 320, 100, 50),
            (100, 100, 20, 20),
            (500, 500, 10, 10),
        ]
        for (anchor, box) in boxes.enumerated() {
            set(0, anchor, box.0)
            set(1, anchor, box.1)
            set(2, anchor, box.2)
            set(3, anchor, box.3)
        }
        set(4, 0, 0.9)
        set(4, 1, 0.1)
        set(4, 2, 0.0)
        set(5, 0, 0.1)
        set(5, 1, 0.8)
        set(5, 2, 0.0)
        let input = try tensor(shape: [1, channels, anchors], values: values)
        let letterbox = try LetterboxTransform(
            imageSize: PixelSize(width: 640, height: 640),
            inputSize: PixelSize(width: 640, height: 640)
        )
        let detections = try YOLODecoder.decode(
            tensor: input,
            classNames: ["cup", "phone"],
            letterbox: letterbox,
            options: YOLODecodingOptions(confidenceThreshold: 0.25)
        )
        XCTAssertEqual(detections.count, 2)
        XCTAssertEqual(detections.map(\.label), ["cup", "phone"])
        XCTAssertEqual(detections[0].box, BoundingBox(x1: 270, y1: 295, x2: 370, y2: 345))
    }

    func testInvalidShapeTensorCannotBeCreated() {
        XCTAssertThrowsError(try ModelTensor(shape: [1, 5], values: [1, 2, 3, 4]))
        XCTAssertThrowsError(try ModelTensor(shape: [0, 5], values: []))
    }
}
