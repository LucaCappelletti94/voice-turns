package org.voiceturns.demo

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.os.Build
import androidx.core.content.ContextCompat
import app.tauri.PermissionState
import app.tauri.annotation.Command
import app.tauri.annotation.Permission
import app.tauri.annotation.PermissionCallback
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Invoke
import app.tauri.plugin.Plugin

@TauriPlugin(
    permissions = [
        Permission(strings = [Manifest.permission.RECORD_AUDIO], alias = "microphone"),
        Permission(strings = [Manifest.permission.POST_NOTIFICATIONS], alias = "notifications")
    ]
)
class MicrophonePlugin(private val activity: Activity) : Plugin(activity) {
    @Command
    fun requestMicrophone(invoke: Invoke) {
        activity.runOnUiThread {
            if (getPermissionState("microphone") == PermissionState.GRANTED) {
                microphonePermission(invoke)
            } else {
                requestPermissionForAlias("microphone", invoke, "microphonePermission")
            }
        }
    }

    @PermissionCallback
    private fun microphonePermission(invoke: Invoke) {
        if (getPermissionState("microphone") != PermissionState.GRANTED) {
            invoke.resolveObject(false)
        } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            getPermissionState("notifications") != PermissionState.GRANTED
        ) {
            requestPermissionForAlias("notifications", invoke, "notificationPermission")
        } else {
            invoke.resolveObject(true)
        }
    }

    @PermissionCallback
    private fun notificationPermission(invoke: Invoke) {
        invoke.resolveObject(getPermissionState("microphone") == PermissionState.GRANTED)
    }

    @Command
    fun startRecording(invoke: Invoke) {
        try {
            ContextCompat.startForegroundService(activity, Intent(activity, MicrophoneService::class.java))
            invoke.resolveObject(true)
        } catch (error: RuntimeException) {
            invoke.reject("Cannot keep microphone recording in the background", error)
        }
    }

    @Command
    fun stopRecording(invoke: Invoke) {
        activity.stopService(Intent(activity, MicrophoneService::class.java))
        invoke.resolveObject(true)
    }
}
