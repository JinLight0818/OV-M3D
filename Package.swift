// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "OVM3DCore",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(name: "OVM3DCore", targets: ["OVM3DCore"]),
    ],
    targets: [
        .target(
            name: "OVM3DCore",
            path: "Sources/OVM3DCore"
        ),
        .testTarget(
            name: "OVM3DCoreTests",
            dependencies: ["OVM3DCore"],
            path: "Tests/OVM3DCoreTests"
        ),
    ]
)
