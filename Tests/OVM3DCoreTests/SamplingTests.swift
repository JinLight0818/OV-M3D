import XCTest
@testable import OVM3DCore

final class SamplingTests: XCTestCase {
    private let patchCoordinates: [(Int, Int)] = [
        (3, 3), (4, 3), (5, 3), (6, 3),
        (3, 4), (4, 4), (5, 4), (6, 4),
        (3, 5), (4, 5), (5, 5), (6, 5),
        (3, 6), (4, 6), (5, 6), (6, 6),
    ]

    func testLinearPercentile() throws {
        assertClose(try XCTUnwrap(DepthMath.percentile([10, 20, 30, 40], 30)), 19)
        assertClose(try XCTUnwrap(DepthMath.percentile([10, 20, 30, 40], 50)), 25)
        assertClose(try XCTUnwrap(DepthMath.percentile([10, 20, 30, 40], 0)), 10)
        assertClose(try XCTUnwrap(DepthMath.percentile([10, 20, 30, 40], 100)), 40)
    }

    func testObjectDepthCentrePatchUsesLinearPercentile() throws {
        var values = [Float](repeating: 5, count: 100)
        values[3 * 10 + 3] = 1
        values[3 * 10 + 4] = 2
        values[4 * 10 + 3] = 3
        values[4 * 10 + 4] = 4
        let depth = try makeDepth(width: 10, height: 10, values: values)
        let z = try XCTUnwrap(
            ObjectMeasurer.depth(
                in: depth,
                box: BoundingBox(x1: 2, y1: 2, x2: 6, y2: 6)
            )
        )
        assertClose(z, 1.9)
    }

    func testObjectDepthRejectsBelowHalfValidRatio() throws {
        var seven = [Float](repeating: 0, count: 100)
        for (x, y) in patchCoordinates.prefix(7) {
            seven[y * 10 + x] = 2
        }
        let rejected = try makeDepth(width: 10, height: 10, values: seven)
        XCTAssertNil(
            ObjectMeasurer.depth(
                in: rejected,
                box: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10)
            )
        )

        var eight = [Float](repeating: 0, count: 100)
        for (x, y) in patchCoordinates.prefix(8) {
            eight[y * 10 + x] = 2
        }
        let accepted = try makeDepth(width: 10, height: 10, values: eight)
        let z = try XCTUnwrap(
            ObjectMeasurer.depth(
                in: accepted,
                box: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10)
            )
        )
        assertClose(z, 2)
    }

    func testDepthRangeFiltersZeroNaNTooNearAndTooFar() throws {
        var values = [Float](repeating: 0, count: 100)
        let samples: [Float] = [
            0.01, .nan, .infinity, 20.5,
            2, 2, 2, 2,
            2, 2, 2, 2,
            0, 0, 0, 0,
        ]
        for ((x, y), value) in zip(patchCoordinates, samples) {
            values[y * 10 + x] = value
        }
        // Exactly half of the centre patch is valid after applying 0.05...20 m.
        let depth = try makeDepth(width: 10, height: 10, values: values)
        let z = try XCTUnwrap(
            ObjectMeasurer.depth(
                in: depth,
                box: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10)
            )
        )
        assertClose(z, 2)
    }

    func testTinyBoxAtImageBorderStillSamplesOnePixel() throws {
        let depth = try makeDepth(width: 10, height: 10, value: 2)
        let z = try XCTUnwrap(
            ObjectMeasurer.depth(
                in: depth,
                box: BoundingBox(x1: -1, y1: -1, x2: 0.4, y2: 0.4)
            )
        )
        assertClose(z, 2)
    }

    func testObjectDepthRejectsZeroAndOutsideBoxes() throws {
        let depth = try makeDepth(width: 10, height: 10)
        XCTAssertNil(
            ObjectMeasurer.depth(
                in: depth,
                box: BoundingBox(x1: 0, y1: 0, x2: 0, y2: 10)
            )
        )
        XCTAssertNil(
            ObjectMeasurer.depth(
                in: depth,
                box: BoundingBox(x1: 20, y1: 20, x2: 30, y2: 30)
            )
        )
    }

    func testObjectMeasurementProducesMetricXYZAndSize() throws {
        let depth = try makeDepth(width: 640, height: 480, value: 2)
        let k = try makeIntrinsics(fx: 500, fy: 400, cx: 320, cy: 240)
        let geometry = try XCTUnwrap(
            ObjectMeasurer.measure(
                in: depth,
                box: BoundingBox(x1: 10, y1: 10, x2: 110, y2: 60),
                intrinsics: k
            )
        )
        assertClose(geometry.x, -1.04)
        assertClose(geometry.y, -1.025)
        assertClose(geometry.z, 2)
        assertClose(geometry.distanceM, (6.132_225 as Double).squareRoot())
        assertClose(geometry.widthCM, 40)
        assertClose(geometry.heightCM, 25)
    }

    func testPointDepthMedianAndPatch() throws {
        var values = [Float](repeating: 2, count: 49)
        var value: Float = 1
        for y in 2...4 {
            for x in 2...4 {
                values[y * 7 + x] = value
                value += 1
            }
        }
        let depth = try makeDepth(width: 7, height: 7, values: values)
        let z = try XCTUnwrap(
            PointDepthSampler.depth(
                in: depth,
                point: PixelPoint(x: 3, y: 3),
                radius: 1
            )
        )
        assertClose(z, 5)
    }

    func testPointDepthRejectsInvalidRatio() throws {
        var values = [Float](repeating: 0, count: 49)
        for index in 0..<24 {
            values[index] = 2
        }
        let depth = try makeDepth(width: 7, height: 7, values: values)
        XCTAssertNil(
            PointDepthSampler.depth(
                in: depth,
                point: PixelPoint(x: 3, y: 3),
                radius: 3
            )
        )
    }

    func testPointDepthBorderClipsPatchAndUsesClippedDenominator() throws {
        var values = [Float](repeating: 0, count: 25)
        for index in [0, 1, 2, 3, 5, 6, 7, 8] {
            values[index] = 2
        }
        let depth = try makeDepth(width: 5, height: 5, values: values)
        let z = try XCTUnwrap(
            PointDepthSampler.depth(
                in: depth,
                point: PixelPoint(x: 0, y: 0),
                radius: 3
            )
        )
        assertClose(z, 2)
        values[0] = 0
        let rejected = try makeDepth(width: 5, height: 5, values: values)
        XCTAssertNil(
            PointDepthSampler.depth(
                in: rejected,
                point: PixelPoint(x: 0, y: 0),
                radius: 3
            )
        )
    }

    func testPointDepthOutOfBoundsNil() throws {
        let depth = try makeDepth(width: 10, height: 10)
        XCTAssertNil(
            PointDepthSampler.depth(
                in: depth,
                point: PixelPoint(x: 10, y: 5),
                radius: 3
            )
        )
        XCTAssertNil(
            PointDepthSampler.depth(
                in: depth,
                point: PixelPoint(x: .nan, y: 5),
                radius: 3
            )
        )
    }

    func testConfidenceThresholdFiltersLowConfidencePixels() throws {
        let values = [Float](repeating: 2, count: 100)
        var confidence = [Float](repeating: 2, count: 100)
        for (x, y) in patchCoordinates.prefix(9) {
            confidence[y * 10 + x] = 0
        }
        let depth = try makeDepth(
            width: 10,
            height: 10,
            values: values,
            confidence: confidence
        )
        let parameters = try SamplingParameters(
            minimumValidRatio: 0.5,
            confidenceMinimum: 1
        )
        XCTAssertNil(
            ObjectMeasurer.depth(
                in: depth,
                box: BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10),
                parameters: parameters
            )
        )
    }
}
