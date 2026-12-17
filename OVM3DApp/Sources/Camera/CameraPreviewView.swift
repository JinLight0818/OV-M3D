import ARKit
import SceneKit
import SwiftUI
import UIKit

struct CameraPreviewView: UIViewRepresentable {
    let session: ARSession
    let onReady: (ARSCNView) -> Void

    final class Coordinator {
        var reported = false
        let onReady: (ARSCNView) -> Void

        init(onReady: @escaping (ARSCNView) -> Void) {
            self.onReady = onReady
        }
    }

    func makeCoordinator() -> Coordinator {
        Coordinator(onReady: onReady)
    }

    func makeUIView(context: Context) -> ARSCNView {
        // VERIFY-ON-MAC: ARSCNView must display the ARSession camera at the
        // same aspect-fill crop used by AspectFillMapper for both directions.
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.scene = SCNScene()
        view.automaticallyUpdatesLighting = false
        view.preferredFramesPerSecond = 60
        view.isUserInteractionEnabled = false
        view.backgroundColor = .black
        view.antialiasingMode = .none
        DispatchQueue.main.async {
            guard !context.coordinator.reported else { return }
            context.coordinator.reported = true
            context.coordinator.onReady(view)
        }
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {
        if uiView.session !== session {
            uiView.session = session
        }
    }
}
