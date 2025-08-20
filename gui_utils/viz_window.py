# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

import numpy as np
from . import glfw_window
from . import gl_utils

try:
    import glfw
    import OpenGL.GL as gl
except ImportError:
    glfw = None
    gl = None

#----------------------------------------------------------------------------

class VisualizationWindow(glfw_window.GlfwWindow):
    def __init__(self, *, title='Visualization', window_width=1024, window_height=1024, **glfw_kwargs):
        # Set default deferred_show to False for immediate visibility
        if 'deferred_show' not in glfw_kwargs:
            glfw_kwargs['deferred_show'] = False
            
        # Keep title bar for dragging
        super().__init__(title=title, window_width=window_width, window_height=window_height, 
                         frameless=False, **glfw_kwargs)
        
        # Visualization specific fields
        self._tex_img = None
        self._tex_obj = None
        self._drag_callback = None
        self._drag_start_pos = None
        self._dragging = False
        self._image_bounds = None  # Store current image bounds for mouse detection
        
        # Set up mouse callbacks for drag interaction
        if glfw is not None:
            glfw.set_mouse_button_callback(self._glfw_window, self._mouse_button_callback)
            glfw.set_cursor_pos_callback(self._glfw_window, self._cursor_pos_callback)
        
    def set_drag_callback(self, callback):
        """Set callback function for drag events. Callback should accept (dx, dy) parameters."""
        self._drag_callback = callback
        
    def _mouse_button_callback(self, window, button, action, mods):
        if glfw is None:
            return
            
        if button == glfw.MOUSE_BUTTON_LEFT:
            if action == glfw.PRESS:
                x, y = glfw.get_cursor_pos(window)
                # Only start dragging if clicking within the image bounds
                if self._image_bounds and self._is_point_in_image(x, y):
                    self._dragging = True
                    self._drag_start_pos = (x, y)
            elif action == glfw.RELEASE:
                self._dragging = False
                self._drag_start_pos = None
                
    def _is_point_in_image(self, x, y):
        """Check if a point is within the image bounds"""
        if not self._image_bounds:
            return False
        img_x, img_y, img_width, img_height = self._image_bounds
        return (img_x <= x <= img_x + img_width and 
                img_y <= y <= img_y + img_height)
                
    def _cursor_pos_callback(self, window, xpos, ypos):
        if self._dragging and self._drag_start_pos and self._drag_callback:
            dx = xpos - self._drag_start_pos[0]
            dy = ypos - self._drag_start_pos[1]
            self._drag_callback(dx, dy)
            self._drag_start_pos = (xpos, ypos)
    
    def begin_frame(self):
        super().begin_frame()
        if gl is None:
            return
            
        # Clear the framebuffer
        gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        
        # Set up viewport
        gl.glViewport(0, 0, self.content_width, self.content_height)
        
    def render_image(self, image, message=None):
        """Render an image or message in the visualization window"""
        if gl is None:
            return
            
        if image is not None:
            # Update texture if needed
            if self._tex_img is not image:
                self._tex_img = image
                if self._tex_obj is None or not self._tex_obj.is_compatible(image=self._tex_img):
                    self._tex_obj = gl_utils.Texture(image=self._tex_img, bilinear=False, mipmap=False)
                else:
                    self._tex_obj.update(self._tex_img)
            
            # Add margin for dragging at top and sides
            margin_top = 40  # Space at top for dragging
            margin_sides = 20  # Space at sides for dragging
            margin_bottom = 20  # Space at bottom for dragging
            
            # Calculate available space for image
            available_width = self.content_width - (margin_sides * 2)
            available_height = self.content_height - margin_top - margin_bottom
            
            # Calculate zoom to fit the image in the available space
            zoom = min(available_width / self._tex_obj.width, available_height / self._tex_obj.height)
            zoom = np.floor(zoom) if zoom >= 1 else zoom
            
            # Calculate image size and position (centered in available space)
            img_width = self._tex_obj.width * zoom
            img_height = self._tex_obj.height * zoom
            img_x = margin_sides + (available_width - img_width) / 2
            img_y = margin_top + (available_height - img_height) / 2
            
            # Store image bounds for mouse detection
            self._image_bounds = (img_x, img_y, img_width, img_height)
            
            # Set up orthographic projection for 2D rendering
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glLoadIdentity()
            gl.glOrtho(0, self.content_width, self.content_height, 0, -1, 1)
            gl.glMatrixMode(gl.GL_MODELVIEW)
            gl.glLoadIdentity()
            
            # Enable texturing
            gl.glEnable(gl.GL_TEXTURE_2D)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_obj.gl_id)
            
            # Draw textured quad
            gl.glBegin(gl.GL_QUADS)
            gl.glTexCoord2f(0, 0); gl.glVertex2f(img_x, img_y)
            gl.glTexCoord2f(1, 0); gl.glVertex2f(img_x + img_width, img_y)
            gl.glTexCoord2f(1, 1); gl.glVertex2f(img_x + img_width, img_y + img_height)
            gl.glTexCoord2f(0, 1); gl.glVertex2f(img_x, img_y + img_height)
            gl.glEnd()
            
            gl.glDisable(gl.GL_TEXTURE_2D)
            
        elif message:
            # For now, just clear the screen when there's a message
            # In a full implementation, you might want to render text here
            pass

#----------------------------------------------------------------------------
