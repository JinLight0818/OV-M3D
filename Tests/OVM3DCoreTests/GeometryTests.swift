import XCTest
@testable import OVM3DCore

final class GeometryTests: XCTestCase {
    func testBackProjectionAtPrincipalPoint() throws {
        let k = try makeIntrinsics(fx: 500, fy: 500, cx: 320, cy: 240)
        let point = try XCTUnwrap(
            BackProjection.point(u: 320, v: 240, depth: 2, intrinsics: k)
        )
        assertClose(point.x, 0)
        assertClose(point.y, 0)
        assertClose(point.z, 2)
        assertClose(point.magnitude, 2)
    }

    func testBackProjectionOffCenterUsesRadialDistance() throws {
        let k = try makeIntrinsics(fx: 600, fy: 500, cx: 320, cy: 240)
        let point = try XCTUnwrap(
            BackProjection.point(u: 620, v: 140, depth: 3, intrinsics: k)
        )
        assertClose(point.x, 1.5)
        assertClose(point.y, -0.6)
        assertClose(point.z, 3)
        assertClose(point.magnitude, (11.61 as Double).squareRoot())
    }

    func testBackProjectionRejectsNonPositiveDepthAndNaN() throws {
        let k = try makeIntrinsics()
        XCTAssertNil(BackProjection.point(u: 1, v: 2, depth: 0, intrinsics: k))
        XCTAssertNil(BackProjection.point(u: 1, v: 2, depth: -1, intrinsics: k))
        XCTAssertNil(BackProjection.point(u: .nan, v: 2, depth: 1, intrinsics: k))
    }

    func testIntrinsicsScaleWithIndependentAxisFactors() throws {
        let k = try makeIntrinsics(fx: 1000, fy: 900, cx: 320, cy: 240)
        let scaled = try k.scaledForDepth(
            depthWidth: 320,
            depthHeight: 120,
            imageWidth: 640,
            imageHeight: 480
        )
        assertClose(scaled.fx, 500)
        assertClose(scaled.fy, 225)
        assertClose(scaled.cx, 160)
        assertClose(scaled.cy, 60)
    }

    func testIntrinsicsRejectInvalidFocalLength() {
        XCTAssertThrowsError(try CameraIntrinsics(fx: 0, fy: 500, cx: 1, cy: 1))
        XCTAssertThrowsError(try CameraIntrinsics(fx: 500, fy: .infinity, cx: 1, cy: 1))
    }

    func testClockwiseIntrinsicsMatchRotatedBackProjection() throws {
        let k = try makeIntrinsics(fx: 500, fy: 400, cx: 320, cy: 240)
        let sourceSize = PixelSize(width: 640, height: 480)
        let rotated = try k.rotated(.clockwise, sourceSize: sourceSize)
        assertClose(rotated.fx, 400)
        assertClose(rotated.fy, 500)
        assertClose(rotated.cx, 240)
        assertClose(rotated.cy, 320)

        let sourcePoint = PixelPoint(x: 400, y: 300)
        let rotatedPoint = ImageRotation.clockwise.map(point: sourcePoint, sourceSize: sourceSize)
        let original = try XCTUnwrap(
            BackProjection.point(u: 400, v: 300, depth: 2, intrinsics: k)
        )
        let mapped = try XCTUnwrap(
            BackProjection.point(
                u: rotatedPoint.x,
                v: rotatedPoint.y,
                depth: 2,
                intrinsics: rotated
            )
        )
        assertClose(mapped.x, -original.y)
        assertClose(mapped.y, original.x)
    }

    func testBoundingBoxIoUAndClipping() throws {
        let first = BoundingBox(x1: 0, y1: 0, x2: 10, y2: 10)
        let second = BoundingBox(x1: 5, y1: 5, x2: 15, y2: 15)
        assertClose(first.intersectionOverUnion(with: second), 25.0 / 175.0)
        let clipped = try XCTUnwrap(
            BoundingBox(x1: -4, y1: -2, x2: 12, y2: 9)
                .clipped(to: PixelSize(width: 10, height: 8))
        )
        XCTAssertEqual(clipped, BoundingBox(x1: 0, y1: 0, x2: 10, y2: 8))
    }

    func testBoundingBoxScalingAndCentre() throws {
        let box = BoundingBox(x1: 10, y1: 20, x2: 30, y2: 60)
        let scaled = try XCTUnwrap(
            box.scaled(
                from: PixelSize(width: 100, height: 100),
                to: PixelSize(width: 50, height: 200)
            )
        )
        XCTAssertEqual(scaled, BoundingBox(x1: 5, y1: 40, x2: 15, y2: 120))
        XCTAssertEqual(scaled.center, PixelPoint(x: 10, y: 80))
    }

    func testDepthMapClockwiseRotation() throws {
        let depth = try makeDepth(
            width: 3,
            height: 2,
            values: [1, 2, 3, 4, 5, 6]
        )
        let rotated = depth.rotated(.clockwise)
        XCTAssertEqual(rotated.width, 2)
        XCTAssertEqual(rotated.height, 3)
        XCTAssertEqual(rotated.values, [4, 1, 5, 2, 6, 3])
    }

    func testDepthMapResizePreservesValidNeighbourhood() throws {
        let depth = try makeDepth(width: 2, height: 2, values: [1, 2, 3, 4])
        let resized = depth.resized(width: 4, height: 4)
        assertClose(resized.rawValue(x: 1, y: 1), 1.75)
        assertClose(resized.rawValue(x: 2, y: 2), 3.25)
        let collapsed = depth.resized(width: 1, height: 1)
        assertClose(collapsed.rawValue(x: 0, y: 0), 2.5)
    }

    func testDepthMapRejectsMismatchedValueCount() {
        XCTAssertThrowsError(try DepthMap(width: 2, height: 2, values: [1, 2, 3]))
    }

    func testLetterboxTransformMapsImageToInputAndBack() throws {
        let transform = try LetterboxTransform(
            imageSize: PixelSize(width: 1280, height: 720),
            inputSize: PixelSize(width: 640, height: 640)
        )
        assertClose(transform.scale, 0.5)
        XCTAssertEqual(transform.resizedSize, PixelSize(width: 640, height: 360))
        assertClose(transform.paddingY, 140)
        let source = BoundingBox(x1: 100, y1: 100, x2: 200, y2: 200)
        let roundTrip = transform.sourceBox(fromInput: transform.inputBox(fromSource: source))
        assertClose(roundTrip.x1, 100)
        assertClose(roundTrip.y1, 100)
        assertClose(roundTrip.x2, 200)
        assertClose(roundTrip.y2, 200)
    }
}
